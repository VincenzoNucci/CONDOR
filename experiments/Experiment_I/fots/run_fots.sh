#!/bin/sh

docker run --cpus="1" -d --rm --name fots_exp1 -e DATAFILE=Experiment_I -v ./Results:/app/results fots:latest
