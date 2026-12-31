# Solar Data Tools Dask Tool

>[!WARNING]
> This feature is under active development. If you'd like to use this, contribute, or have any
> questions, feel free to open an issue or submit a PR. You can find our Contribution Guidelines
> [here](https://solar-data-tools.readthedocs.io/en/dev/index_dev.html).

We developed the Solar Data Tools (SDT) Dask Tool to provide users with a convenient way to run the SDT
pipelines and analyses on large amounts of data in a scalable and parallelized way, either locally
or on various computing infrastructures. You can read more about the goals of the project and the development process
in our PVSC paper [here](https://drive.google.com/file/d/1uczjlfNChn6qM8hn6ary5NLaR2QmLEhz/view?usp=drive_link).

This tool is a configurable system that is accessible and relatively easy to run for users with different computational environments.
We use Dask to provide cloud deployment and parallelization of our pipelines, but you don't need to have Dask experience to run it. The tool has three main components, two of which need to be defined by the use: where the data comes from ("dataplug") and where to run the pipelines ("client"). The third is
the Dask runner that uses the other two components to pull the data and execute the SDT pipelines and computations.

To get started, take a look at the local run example [here](./examples/tool_demo_local.ipynb) or the AWS Fargate example [here](./examples/tool_demo_fargate.ipynb). Additionally,
each component has a README.md with more information. See the dataplugs README [here](dataplugs/README.md) and the clients README [here](clients/README.md).

## Installation

>[!NOTE]
> The SDT Dask tool only supports Python versions 3.10 to 3.12. If you'd like to use our provided Docker image to run on the cloud,
> your local environment needs to have Python 3.12 installed.

To install the development version of this tool, in a fresh Python environment, run from the root of the project:

```bash
$ pip install -e ".[dask]"
```

The Dask extra includes `boto3` for the S3 data plug. You can check the
installation without connecting to AWS by running
`python -c "from sdt_dask.dataplugs.S3Bucket_plug import S3Bucket"`.

For the provided Docker image, use Python 3.12 locally. The extra pins the
main Dask packages, but other versions can differ. Check the scheduler,
workers and local environment before running a job. See the
[Docker README](../docker/README.md).

## Basic Usage

To use the tool, you'll need a Runner class. You will need to provide a Dask Client to instantiate, and optionally the directory where you'd like the output saved.
Then provide a Dataplug, a list of keys, and any custom arguments you wish pass to the `run_pipeline` and call `set_up(keys, dataplug, **kwargs)`.
Keys should be a list of tuples according to the dataplug requirements (see the dataplugs [documentation](dataplugs/README.md) for more info).
Finally, call `get_result()` to run and save the dask report and summary report.

### Client and cluster ownership

Earlier versions called `client.shutdown()` after writing the reports.
`get_result()` now leaves the supplied client and cluster running, so you
can submit more work after success or failure. If you previously relied
on automatic shutdown, add cleanup where you create the resources.

For a dedicated cluster, use the client as a context manager and close the
cluster in `finally`. This also releases dedicated cloud workers when setup,
computation or report writing fails. Keep shared resources open for their
owner to close.

```python
from sdt_dask.dask_tool.runner import Runner
from sdt_dask.dataplugs.csv_plug import LocalFiles
from sdt_dask.clients.local_client import LocalClient

dataplug = LocalFiles(path_to_files=path_to_files)
keys = some_list_of_file_names
client_setup = LocalClient(workers=4, threads=3, memory=5)
try:
    with client_setup.init_client() as client:
        runner = Runner(client, output_path="../results/")
        runner.set_up(keys, dataplug, fix_shifts=True, verbose=True)
        runner.get_result()
finally:
    if client_setup.cluster is not None:
        client_setup.cluster.close()
```

Examples usage of other combinations of provided dataplugs and clients can be found in the [examples](examples) directory.
