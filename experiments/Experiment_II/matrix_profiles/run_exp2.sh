#!/bin/sh

docker run --cpus="1" -d --rm --name matrix_profiles_exp2 -e DATAFILE=Experiment_II -v ./Results:/app/Results/ matrix_profiles:latest
