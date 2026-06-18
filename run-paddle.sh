#!/bin/bash

# Run paddle App with specified configurations
ovhai app run \
	--name paddle-ai \
	--flavor ai1-le-1-gpu \
	--gpu 1 \
	--replicas 1 \
	--default-http-port 8080 \
	--unsecure-http \
	--env UVICORN_LOG_LEVEL=debug \
	5q65r422.c1.gra9.container-registry.ovh.net/paddle-ai/paddleocr-vl:latest