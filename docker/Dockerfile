FROM python:3.12 as base

WORKDIR /root
RUN mkdir sdt
WORKDIR /root/sdt

# Resolve the image's boto3 pin together with the Dask cloud dependencies.
RUN pip install "solar-data-tools[dask]" "boto3==1.34.131"
