import csv
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def test_download_lists_have_every_video_sensor_pair():
    directory = Path(__file__).resolve().parents[2] / "dataloader"
    with (directory / "cmhad_files.csv").open() as stream:
        files = list(csv.DictReader(stream))
    names = {item["name"] for item in files}
    assert len(files) == len(names) == 480
    assert len({item["file_id"] for item in files}) == 480
    for application in ["tv", "tr"]:
        for subject in range(1, 13):
            for trial in range(1, 11):
                assert f"video_sub{subject}_{application}{trial}.avi" in names
                assert f"inertial_sub{subject}_{application}{trial}.csv" in names
    for prefix, filename in [("inertial_", "cmhad_csv_urls.txt"), ("video_", "cmhad_video_urls.txt")]:
        urls = (directory / filename).read_text().splitlines()
        expected = {"f_" + item["file_id"] for item in files if item["name"].startswith(prefix)}
        assert len(urls) == 240
        assert {parse_qs(urlparse(url).query)["file_id"][0] for url in urls} == expected
