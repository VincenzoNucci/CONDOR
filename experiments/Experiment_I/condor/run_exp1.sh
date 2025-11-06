#!/bin/sh

docker run --cpus="1" -d --rm --name condor_EXP1_50_20 -v ./EXP1_WS50_WR20:/repo/results -e DATAFILE=Experiment_I -e WINDOW_SIZE=50 -e ROLLING_SIZE=20 condor:latest

docker run --cpus="1" -d --rm --name condor_EXP1_100_40 -v ./EXP1_WS100_WR40:/repo/results -e DATAFILE=Experiment_I -e WINDOW_SIZE=100 -e ROLLING_SIZE=40 condor:latest

docker run --cpus="1" -d --rm --name condor_EXP1_250_100 -v ./EXP1_WS250_WR100:/repo/results -e DATAFILE=Experiment_I -e WINDOW_SIZE=250 -e ROLLING_SIZE=100 condor:latest

docker run --cpus="1" -d --rm --name condor_EXP1_500_250 -v ./EXP1_WS500_WR250:/repo/results -e DATAFILE=Experiment_I -e WINDOW_SIZE=500 -e ROLLING_SIZE=250 condor:latest