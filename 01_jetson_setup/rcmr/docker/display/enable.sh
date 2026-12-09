sudo docker run -it -d \
    --restart always \
    --runtime nvidia \
    --network host \
    --privileged \
    --name=rcmr_display \
    $RCMR_DOCKER_REMOTE/rcmr:display-$RCMR_VERSION-$L4T_VERSION
