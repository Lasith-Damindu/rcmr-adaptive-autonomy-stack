sudo docker build \
    --build-arg BASE_IMAGE=$RCMR_DOCKER_REMOTE/rcmr:models-$RCMR_VERSION-$L4T_VERSION \
    -t $RCMR_DOCKER_REMOTE/rcmr:jupyter-$RCMR_VERSION-$L4T_VERSION \
    -f Dockerfile .
