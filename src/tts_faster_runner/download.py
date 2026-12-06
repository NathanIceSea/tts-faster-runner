"""Download one model's files. Runs as a child process so the service can cancel it."""
import json
import sys


def main():
    from huggingface_hub import snapshot_download

    job = json.loads(sys.argv[1])
    snapshot_download(job["repo"], revision=job["revision"], allow_patterns=job["patterns"],
                      local_dir=job["directory"])


if __name__ == "__main__":
    main()
