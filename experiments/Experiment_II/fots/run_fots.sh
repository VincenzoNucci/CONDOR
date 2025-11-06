#!/bin/sh

docker run --cpus="1" -d --rm --name fots_exp2 -e DATAFILE=Experiment_II -v ./Results:/app/results fots:latest
