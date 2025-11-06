#!/bin/sh

docker run --cpus="1" -d --rm --name matrix_profiles_exp1 -e DATAFILE=Experiment_I -v ./Results:/app/Results/ matrix_profiles:latest
