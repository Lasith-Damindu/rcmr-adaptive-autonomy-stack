#!/bin/bash

sudo docker push $RCMR_DOCKER_REMOTE/rcmr:camera-$RCMR_VERSION-$L4T_VERSION
sudo docker push $RCMR_DOCKER_REMOTE/rcmr:jupyter-$RCMR_VERSION-$L4T_VERSION
sudo docker push $RCMR_DOCKER_REMOTE/rcmr:display-$RCMR_VERSION-$L4T_VERSION
