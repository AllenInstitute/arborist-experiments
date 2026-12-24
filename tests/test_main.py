"""Exercise curated merge staging without an image store."""

from arborist_experiments.tasks.merge_detection.stage import Sites


def test_curated_sites_use_world_coordinates(tmp_path):
    fragments = tmp_path / "fragments/world"
    fragments.mkdir(parents=True)
    (fragments / "1.swc").write_text("1 2 100 80 10 1 -1\n2 2 170 80 10 1 1\n")
    for folder, x in [("merge_sites", 100), ("nonmerge_sites", 170)]:
        directory = tmp_path / folder
        directory.mkdir()
        (directory / "site.swc").write_text(f"1 2 {x} 80 10 1 -1\n")

    # This brain uses only annotated sites, with no sampled negatives.
    sites = Sites.curated("715345", tmp_path)

    assert [site["label"] for site in sites.data] == [1, 0]
    assert sites.graph.node_xyz[sites.nodes].tolist() == [[100, 80, 10], [170, 80, 10]]
