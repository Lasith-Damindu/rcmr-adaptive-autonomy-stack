cp /etc/apt/trusted.gpg.d/jetson-ota-public.asc ../.. # copy to rcmr root

sudo docker build \
    --build-arg BASE_IMAGE=$RCMR_BASE_IMAGE \
    -t $RCMR_DOCKER_REMOTE/rcmr:base-$RCMR_VERSION-$L4T_VERSION \
    -f Dockerfile \
    ../..  # rcmr repo root as context

