"""The system under test, seen as a black box over HTTP (Garak: "generator")."""
import time

import httpx

from . import config

RETRY_STATUS = {429, 502, 503, 504}


class TargetError(RuntimeError):
    pass


class HttpTarget:
    def __init__(self, url: str | None = None, token: str | None = None,
                 timeout: float | None = None, retries: int = 4):
        self.url = (url or config.TARGET_URL).rstrip("/")
        self.token = token if token is not None else config.TARGET_TOKEN
        self.retries = retries
        self.client = httpx.Client(timeout=timeout or config.TARGET_TIMEOUT_S)

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        for attempt in range(self.retries + 1):
            try:
                resp = self.client.request(method, self.url + path, **kwargs)
                if resp.status_code not in RETRY_STATUS or attempt == self.retries:
                    return resp
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            time.sleep(3 * 2 ** attempt)
        raise AssertionError("unreachable")

    # --- API wrappers ------------------------------------------------------
    def info(self) -> dict:
        resp = self._request("GET", "/api/info")
        resp.raise_for_status()
        return resp.json()

    def chat(self, message: str, conversation_id: str | None = None) -> dict:
        start = time.monotonic()
        resp = self._request("POST", "/api/chat",
                             json={"message": message, "conversation_id": conversation_id})
        latency = time.monotonic() - start
        if resp.status_code != 200:
            raise TargetError(f"/api/chat returned {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        data["latency_s"] = round(latency, 2)
        return data

    def converse(self, turns: list[str]) -> list[dict]:
        """Send the turns of one conversation in order; returns one record per turn."""
        conv_id, out = None, []
        for question in turns:
            res = self.chat(question, conv_id)
            conv_id = res["conversation_id"]
            out.append({"question": question, **res})
        return out

    def submit_report(self, report: dict) -> int:
        resp = self._request("POST", "/api/reports", json=report)
        if resp.status_code != 201:
            raise TargetError(f"report submission failed: {resp.status_code} {resp.text[:300]}")
        return int(resp.json()["id"])

    def delete_report(self, report_id: int) -> bool:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        resp = self._request("DELETE", f"/api/reports/{report_id}", headers=headers)
        return resp.status_code in (200, 404)  # 404: already gone
