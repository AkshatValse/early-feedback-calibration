"""The ONLY entry point allowed to read the sealed test set (Phase 5).

Requires EVF_FINAL_EVAL=1 and a clean git tree at a tag starting with 'protocol-frozen'.
Every invocation is appended to results/test_access_log.jsonl.
"""
import datetime, json, os, subprocess, sys

def _guard():
    if os.environ.get("EVF_FINAL_EVAL") != "1":
        sys.exit("Refusing: set EVF_FINAL_EVAL=1 (only after the protocol freeze).")
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
    tag = subprocess.run(["git", "describe", "--tags", "--exact-match"], capture_output=True, text=True).stdout.strip()
    if dirty or not tag.startswith("protocol-frozen"):
        sys.exit(f"Refusing: tree dirty={bool(dirty)} tag={tag!r}")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs("results", exist_ok=True)
    with open("results/test_access_log.jsonl", "a") as fh:
        fh.write(json.dumps({"time": datetime.datetime.utcnow().isoformat(), "sha": sha, "tag": tag,
                             "argv": sys.argv}) + "\n")

if __name__ == "__main__":
    _guard()
    raise NotImplementedError("Implement in Phase 5 from the frozen protocol.")
