import sys

from dotenv import load_dotenv

from rag.pipeline import answer, ingest


def main() -> None:
    load_dotenv()

    if len(sys.argv) < 2:
        print('Kullanım:\n  python main.py ingest\n  python main.py ask "sorunuz"')
        return

    command = sys.argv[1]
    if command == "ingest":
        ingest()
    elif command == "ask" and len(sys.argv) > 2:
        print(answer(" ".join(sys.argv[2:])))
    else:
        print("Geçersiz komut. 'ingest' veya 'ask \"soru\"' kullanın.")


if __name__ == "__main__":
    main()
