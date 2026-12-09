source configure.sh

JUPYTER_WORKSPACE=${1:-$HOME}  # default to $HOME
RCMR_CAMERA=${2:-opencv_gst_camera}  # default to opencv

if [ "$RCMR_CAMERA" = "zmq_camera" ]
then
	./camera/enable.sh
fi

./display/enable.sh
./jupyter/enable.sh $JUPYTER_WORKSPACE $RCMR_CAMERA
