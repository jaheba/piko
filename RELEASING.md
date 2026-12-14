# Releasing Piko

The [Release workflow](.github/workflows/release.yml) builds all four
distributions from one commit. Publishing a stable GitHub Release starts
publication to PyPI. Drafts, pre-releases, manual runs and tag pushes alone
never publish packages.

## One-time setup

Restrict all GitHub environments to version tags. Configure GitHub
Trusted Publishing on PyPI for owner `jaheba`, repository `piko` and
workflow `release.yml`. PyPI requires distinct configurations for
each pending project.

| PyPI project | GitHub environment |
| --- | --- |
| `piko-piko` | `pypi` |
| `piko-np` | `pypi` |
| `piko-science` | `pypi-science` |
| `piko-parquet` | `pypi-parquet` |

Use [project publishing settings](https://pypi.org/manage/project/piko-piko/settings/publishing/)
for `piko-piko`. For the first release of `piko-science`,
add a [pending publisher](https://pypi.org/manage/account/publishing/)
for that name. Subsequent releases reuse the publishers. The workflow
uses short-lived credentials and needs no PyPI API token in GitHub.

## Prepare and publish

1. Set the same stable version in all four package manifests and the
   exact `piko-piko` and `piko-np` dependency pins. Run `uv lock` and add a matching
   `## X.Y.Z` section to `CHANGELOG.md`.
2. Merge the changes into `main`. In **Actions → Release → Run workflow**,
   select `main`. Check the test results and inspect the `release` artifact
   containing the four wheels, four source archives and release notes.
3. [Draft a GitHub Release](https://github.com/jaheba/piko/releases/new)
   targeting the tested commit. Use the exact version as the tag, such as
   `0.3.0` without a `v` prefix. Copy the text from `notes.md` into the
   release description. Save as a draft until ready.
4. Choose **Publish release**. The workflow checks the release tag against
   the package versions, runs tests, publishes core and arrays followed by
   Parquet and science, and attaches the eight files to that GitHub Release.

If publication stops midway, fix the publisher configuration as needed and
rerun the failed jobs on the original run to reuse the tested artifacts.
If the files themselves need changing after an upload, prepare a new version.
