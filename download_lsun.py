import argparse
import io
import lmdb
from pathlib import Path
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm
from huggingface_hub import snapshot_download


REPO_ID = "konpat/lsun-bedroom-256-lmdb"


def download_dataset(download_dir):
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(download_dir),
        max_workers=8,
    )
    return Path(path)


def find_lmdb(root):
    for path in root.rglob("data.mdb"):
        return path.parent

    raise FileNotFoundError("Cannot find data.mdb")


def extract_image(task):
    key, value, output_dir, image_format = task

    filename = key.decode("utf-8", errors="replace")

    # DiffAE-style LMDB may contain metadata entries.
    if filename == "length":
        return False

    filename = filename.replace("/", "_").replace("\\", "_")

    try:
        with Image.open(io.BytesIO(value)) as image:
            source_format = image.format

            if image_format == "original":
                ext = {
                    "JPEG": "jpg",
                    "PNG": "png",
                    "WEBP": "webp",
                }.get(source_format)

                if ext is not None:
                    output_path = output_dir / f"{filename}.{ext}"

                    if not output_path.exists():
                        output_path.write_bytes(value)

                    return True

                ext = "png"
            else:
                ext = image_format

            output_path = output_dir / f"{filename}.{ext}"

            if output_path.exists():
                return True

            image = image.convert("RGB")

            if ext == "jpg":
                image.save(output_path, quality=95)
            else:
                image.save(output_path)

            return True

    except Exception as e:
        print(f"Failed to extract {filename}: {e}")
        return False


def extract_lmdb(
    lmdb_path,
    output_dir,
    workers=16,
    limit=None,
    image_format="original",
):
    output_dir.mkdir(parents=True, exist_ok=True)

    env = lmdb.open(
        str(lmdb_path),
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
    )

    with env.begin() as txn:
        num_entries = txn.stat()["entries"]

        if txn.get(b"length") is not None:
            num_entries -= 1

        total = (
            min(num_entries, limit)
            if limit is not None
            else num_entries
        )

    print(f"LMDB path: {lmdb_path}")
    print(f"Number of entries: {num_entries:,}")
    print(f"Output directory: {output_dir}")
    print(f"Extracting: {total:,} images")

    def task_generator():
        with env.begin() as txn:
            cursor = txn.cursor()
            count = 0

            for key, value in cursor:
                if key == b"length":
                    continue

                if limit is not None and count >= limit:
                    break

                yield key, value, output_dir, image_format
                count += 1

    success = 0

    with Pool(processes=workers) as pool:
        results = pool.imap_unordered(
            extract_image,
            task_generator(),
            chunksize=128,
        )

        for result in tqdm(
            results,
            total=total,
            desc="Extracting images",
            unit="img",
        ):
            success += int(result)

    env.close()

    print(f"Successfully extracted: {success:,}")
    print(f"Failed: {total - success:,}")


def main(args):
    download_dir = Path(args.download_dir)
    output_dir = Path(args.output_dir)

    if args.skip_download:
        dataset_path = download_dir
    else:
        dataset_path = download_dataset(download_dir)

    lmdb_path = find_lmdb(dataset_path)

    extract_lmdb(
        lmdb_path=lmdb_path,
        output_dir=output_dir,
        workers=args.workers,
        limit=args.limit,
        image_format=args.format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--download-dir",
        type=str,
        default="./lsun-bedroom-lmdb",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./lsun-bedroom-256",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--format",
        choices=["original", "jpg", "png"],
        default="original",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
    )

    main(parser.parse_args())