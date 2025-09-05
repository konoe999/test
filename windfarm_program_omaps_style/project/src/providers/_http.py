import time, random, requests

_DEFAULT_HEADERS = {
    "User-Agent": "windfarm-app/1.0",
    "Accept": "*/*",
    "Connection": "close",
}

def http_get(url, headers=None, timeout=300, max_retries=3, backoff=1.6, stream=False):
    h = {**_DEFAULT_HEADERS, **(headers or {})}
    err = None
    for i in range(max_retries + 1):
        try:
            with requests.Session() as s:
                s.trust_env = True
                r = s.get(url, headers=h, timeout=timeout, stream=stream)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = e
            if i == max_retries:
                break
            time.sleep((backoff ** i) + random.random() * 0.35)
    raise err

def http_post(url, data=None, headers=None, timeout=300, max_retries=3, backoff=1.6, stream=False):
    h = {**_DEFAULT_HEADERS, **(headers or {})}
    err = None
    for i in range(max_retries + 1):
        try:
            with requests.Session() as s:
                s.trust_env = True
                r = s.post(url, data=data or {}, headers=h, timeout=timeout, stream=stream)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = e
            if i == max_retries:
                break
            time.sleep((backoff ** i) + random.random() * 0.35)
    raise err
