WORKSPACE=$1
RCMR_CAMERA=${2:-opencv_gst_camera}

# set default swap limit as unlimited
if [[ -z "$RCMR_JUPYTER_MEMORY_SWAP" ]]
then
	export RCMR_JUPYTER_MEMORY_SWAP=-1
fi

if [[ -z "$RCMR_JUPYTER_MEMORY" ]]
then

	sudo docker run -it -d \
	    --restart always \
	    --runtime nvidia \
	    --network host \
	    --privileged \
	    --device /dev/video* \
	    --volume /dev/bus/usb:/dev/bus/usb \
	    --volume /tmp/argus_socket:/tmp/argus_socket \
	    -p 8888:8888 \
	    -v $WORKSPACE:/workspace \
	    --workdir /workspace \
	    --name=rcmr_jupyter \
	    --memory-swap=$RCMR_JUPYTER_MEMORY_SWAP \
	    --env RCMR_DEFAULT_CAMERA=$RCMR_CAMERA \
	    $RCMR_DOCKER_REMOTE/rcmr:jupyter-$RCMR_VERSION-$L4T_VERSION

else

	sudo docker run -it -d \
	    --restart always \
	    --runtime nvidia \
	    --network host \
	    --privileged \
	    --device /dev/video* \
	    --volume /dev/bus/usb:/dev/bus/usb \
	    --volume /tmp/argus_socket:/tmp/argus_socket \
	    -p 8888:8888 \
	    -v $WORKSPACE:/workspace \
	    --workdir /workspace \
	    --name=rcmr_jupyter \
	    --memory=$RCMR_JUPYTER_MEMORY \
	    --memory-swap=$RCMR_JUPYTER_MEMORY_SWAP \
	    --env RCMR_DEFAULT_CAMERA=$RCMR_CAMERA \
	    $RCMR_DOCKER_REMOTE/rcmr:jupyter-$RCMR_VERSION-$L4T_VERSION

fi
