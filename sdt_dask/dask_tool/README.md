## Using The Dask SDT Runner

To use the Runner class, you will provide a Dask Client to initialize the class and optionally the directory where you'd like the output saved. Then provide a Dataplug, a list of keys, and any custom arguments you wish pass to the `run_pipeline` and call `set_up(keys, dataplug, **kwargs)`. Keys should be a list of tuples according to the dataplug requirements (see the dataplugs documentation for more info). Finally, call `get_result()` to run and save the dask report and summary report.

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

Examples usage of other combinations of provided dataplugs and clients can be found in the [examples](../examples/) directory.
