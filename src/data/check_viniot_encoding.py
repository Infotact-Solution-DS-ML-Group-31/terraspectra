
from pathlib import Path
import codecs

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT
    / "data/raw/external/viniot_grapevine"
    / "tab_all_expended_element.csv"
)

ENCODINGS = [
    "utf-8-sig",
    "cp1252",
    "latin-1"
]

CHUNK_SIZE = 1024 * 1024


def check_encoding(encoding):
    decoder = codecs.getincrementaldecoder(encoding)(
        errors="strict"
    )

    try:
        with DATASET.open("rb") as file:
            while True:
                chunk = file.read(CHUNK_SIZE)

                if not chunk:
                    break

                decoder.decode(chunk, final=False)

            decoder.decode(b"", final=True)

        print(f"{encoding}: PASS")
        return True

    except UnicodeDecodeError as error:
        print(f"{encoding}: FAILED")
        print(f"Reason: {error}")
        return False


if __name__ == "__main__":
    print("Checking VINIoT dataset encoding...\n")

    for encoding in ENCODINGS:
        check_encoding(encoding)
