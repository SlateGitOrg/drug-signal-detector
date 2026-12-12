import re

import pytest

from drug_signal_detector.cli import build_parser, format_table, main
from drug_signal_detector.synth import write_corpus

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run(capsys, *argv):
    assert main(list(argv)) == 0
    out = capsys.readouterr().out
    return re.sub(r"[ \t]+", " ", ANSI.sub("", out))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory, corpus):
    path = tmp_path_factory.mktemp("corpus")
    write_corpus(corpus, path)
    return path


def table_rows(out):
    """Data rows of the first table in the output (rank in the first column)."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if set(line.replace(" ", "")) == {"-"}) + 1
    rows = []
    for line in lines[start:]:
        if "pairs flagged" in line or not re.match(r"^ ?\d+ ", line):
            break
        rows.append(line.split())
    return rows


def test_gen_writes_the_corpus(tmp_path, capsys):
    out = run(capsys, "gen", "--out", str(tmp_path / "d"), "--cases", "200")
    assert "wrote 200 narratives" in out
    assert {p.name for p in (tmp_path / "d").iterdir()} == {
        "narratives.jsonl",
        "mentions.jsonl",
        "truth.json",
    }


def test_extract_prints_the_mention_table(data_dir, capsys):
    out = run(capsys, "extract", "--data", str(data_dir), "--case", "C00001", "--limit", "0")
    lines = out.splitlines()
    assert lines[0].startswith("case kind text concept modifier trigger span")
    assert all(line.startswith("C00001 ") for line in lines[2:])
    assert "affirmed" in out and "more mentions" not in out


def test_extract_limit_elides_the_rest(data_dir, capsys):
    out = run(capsys, "extract", "--data", str(data_dir), "--limit", "3")
    assert len(out.splitlines()) == 2 + 3 + 1
    assert "... " in out and "more mentions" in out


def test_signals_gps_table(data_dir, capsys):
    out = run(capsys, "signals", "--data", str(data_dir), "--top", "5")
    assert "flag rule: EB05 >= 2" in out
    assert "# drug preferred term n E PRR EBGM EB05 flag truth" in out
    rows = table_rows(out)
    assert [r[0] for r in rows] == ["1", "2", "3", "4", "5"]
    assert rows[0][-1] == "signal" and rows[0][-2] == "yes"


def test_signals_evans_lists_only_flagged_pairs(data_dir, capsys):
    out = run(capsys, "signals", "--data", str(data_dir), "--method", "evans", "--top", "50")
    rows = table_rows(out)
    assert len(rows) > 10 and all(r[-2] == "yes" for r in rows)
    prr = [float(r[-5]) for r in rows]
    assert prr == sorted(prr, reverse=True)


def test_signals_can_ignore_modifiers(data_dir, capsys):
    out = run(capsys, "signals", "--data", str(data_dir), "--ignore-modifiers", "--top", "12")
    assert "modifiers ignored" in out and "decoy" in out


def test_ablate_reports_both_effects(data_dir, capsys):
    out = run(capsys, "ablate", "--data", str(data_dir))
    assert "removed by context handling: 3 (3 decoy)" in out
    assert re.search(r"removed by shrinkage: \d+ \(\d+ rare, \d+ unplanted\)", out)
    assert "[decoy]: n " in out and "[rare]: n 3, E " in out


def test_evaluate_reports_extraction_and_recovery(data_dir, capsys):
    out = run(capsys, "evaluate", "--data", str(data_dir))
    assert "affirmed events: precision" in out and "modifier accuracy" in out
    assert "gps signals 4/4, decoys 0/3, rare 0/5" in out
    assert "gps with modifiers ignored: signals 4/4, decoys 3/3" in out


def test_generated_in_memory_matches_file_input(tmp_path, capsys):
    run(capsys, "gen", "--out", str(tmp_path), "--cases", "700", "--seed", "3")
    a = run(capsys, "signals", "--data", str(tmp_path), "--top", "4")
    b = run(capsys, "signals", "--cases", "700", "--seed", "3", "--top", "4")
    assert a == b


def test_format_table_alignment():
    text = format_table(["a", "bb"], [["x", "1"], ["yyy", "22"]], left=[0])
    assert text.splitlines() == ["a    bb", "---  --", "x     1", "yyy  22"]


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
