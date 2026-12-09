#!/usr/bin/env python3

import rospy
import sys
import os
import time
import argparse
import cv2
import pycuda.autoinit
import ctypes
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
from trt_model import detect
from trt_model import get_input_shape
from trt_model import allocate_buffers
from std_msgs.msg import String
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Twist


def load_engine(model):
    try:
        ctypes.cdll.LoadLibrary('/home/rcmr/catkin_ws/src/object_detection/src/plugins/libyolo_layer.so')
    except OSError as e:
        raise SystemExit('ERROR: failed to load ./plugins/libyolo_layer.so.  '
                     'Did you forget to do a "make" in the "./plugins/" '
                     'subdirectory?') from e


    trt_logger = trt.Logger(trt.Logger.INFO)
    TRTbin = model
    with open(TRTbin, 'rb') as f, trt.Runtime(trt_logger) as runtime:
        return runtime.deserialize_cuda_engine(f.read())


def draw_boxes_cv2(img, boxes, confs, clss,cls_dict):


    red = (0, 0, 255)
    blue = (255, 0, 0)
    green = (0, 255, 0)
    indigo = (75, 0, 130)
    orange = (0, 140, 255)
    Pink = (207, 3, 252)
    colors = [red, blue, green, indigo, orange,Pink]
    for i in range(len(boxes)):

        class_name = cls_dict[clss[i]]
        x1 = int(boxes[i][0])
        y1 = int(boxes[i][1])
        x2 = int(boxes[i][2])
        y2 = int(boxes[i][3])
        img = cv2.rectangle(img, (x1, y1), (x2, y2), colors[int(clss[i])], 2)

        if((y1-25)>0):
            prx1 = x1
            pry1 = y1-4

            rx1 = x1
            ry1 = y1-23
            rx2 = x1+195
            ry2 = y1

        else:
            prx1 = x1
            pry1 = y2+15

            rx1 = x1
            ry1 = y2
            rx2 = x1+195
            ry2 = y1+23

        string1 = class_name + "  " + str(round(confs[i], 2))
        img = cv2.rectangle(img, (rx1, ry1), (rx2, ry2), colors[int(clss[i])], -1)
        img = cv2.putText(img, string1, (prx1, pry1), cv2.FONT_HERSHEY_TRIPLEX, 0.6, (255,255,255), 1)


    return img


def draw_boxes_cv2_one(img, boxes, confs, clss,cls_dict):


    red = (0, 0, 255)
    blue = (255, 0, 0)
    green = (0, 255, 0)
    indigo = (75, 0, 130)
    orange = (0, 140, 255)
    Pink = (207, 3, 252)

    colors = [red, blue, green, indigo, Pink]


    class_name = cls_dict[int(clss)]
    x1 = int(boxes[0])
    y1 = int(boxes[1])
    x2 = int(boxes[2])
    y2 = int(boxes[3])
    img = cv2.rectangle(img, (x1, y1), (x2, y2), colors[int(clss)], 2)

    if((y1-25)>0):
        prx1 = x1
        pry1 = y1-4

        rx1 = x1
        ry1 = y1-23
        rx2 = x1+195
        ry2 = y1

    else:
        prx1 = x1
        pry1 = y2+15

        rx1 = x1
        ry1 = y2
        rx2 = x1+195
        ry2 = y1+23

    string1 = class_name + "  " + str(round(confs, 2))
    img = cv2.rectangle(img, (rx1, ry1), (rx2, ry2), colors[int(clss)], -1)
    img = cv2.putText(img, string1, (prx1, pry1), cv2.FONT_HERSHEY_TRIPLEX, 0.6, (255,255,255), 1)


    return img

def constrain_to_range(x):
    if x > 0.7:
        return 0.7
    elif x < -0.7:
        return -0.7
    else:
        return x


def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1920,
    capture_height=1080,
    display_width=960,
    display_height=540,
    framerate=30,
    flip_method=0,
):
    return (
        "nvarguscamerasrc sensor-id=%d ! "
        "video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, framerate=(fraction)%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink"
        % (
            sensor_id,
            capture_width,
            capture_height,
            framerate,
            flip_method,
            display_width,
            display_height,
        )
    )

def stop(pub):
    twist = Twist()
    twist.linear.x = 0.0
    twist.angular.z = 0.0
    pub.publish(twist)

def turn_left(pub, angular_speed=0.5, duration=1.0):
    twist = Twist()
    twist.linear.x = 0.0
    twist.angular.z = angular_speed
    pub.publish(twist)
    rospy.sleep(duration)
    stop(pub)

def turn_right(pub, angular_speed=0.5, duration=1.0):
    twist = Twist()
    twist.linear.x = 0.0
    twist.angular.z = -angular_speed
    pub.publish(twist)
    rospy.sleep(duration)
    stop(pub)

def move_forward(pub, speed=0.2, duration=1.0):
    twist = Twist()
    twist.linear.x = speed
    twist.angular.z = 0.0
    pub.publish(twist)
    rospy.sleep(duration)
    stop(pub)


def main():
    global latest_image


    rospy.init_node('object_detection',anonymous=True)

    model = '/home/rcmr/catkin_ws/src/object_detection/src/yolov4.trt'
    letter_box = True
    conf_th = 0.50
    cuda_ctx = None

    cls_dict = {0:'go',1:'right' ,2:'park' ,3:'red' ,4:'green' , 5:'crosswalk'}


    engine = load_engine(model)
    input_shape = get_input_shape(engine)

    topic1 = '/result_img'
    topic2 = '/cmd_vel'
    pub1 = rospy.Publisher(topic1, CompressedImage, queue_size=10)
    vel_pub = rospy.Publisher(topic2, Twist, queue_size=10)


    # Set host input to the image. The do_inference() function
    # will copy the input to the GPU before executing.
    if cuda_ctx:
        cuda_ctx.push()

    try:
        context = engine.create_execution_context()
        inputs, outputs, bindings, stream = allocate_buffers(engine)

    except Exception as e:
        raise RuntimeError('fail to allocate CUDA resources') from e
    finally:
        if cuda_ctx:
            cuda_ctx.pop()


    single_picture = False
    if single_picture:
        image_src = cv2.imread('/home/rcmr/catkin_ws/src/object_detection/src/image_1.jpg')
        image_src = cv2.resize(image_src, (720, 405))

        boxes, confs, clss = detect(engine,image_src,input_shape,inputs, outputs, bindings,context, stream,conf_th)
        image_src = draw_boxes_cv2(image_src, boxes, confs, clss,cls_dict)

        cv2.imshow("test image", image_src)
        cv2.waitKey(0)   # update GUI window

    else:
        video_capture = cv2.VideoCapture(gstreamer_pipeline(flip_method=0), cv2.CAP_GSTREAMER)

        while not rospy.is_shutdown() and video_capture.isOpened():

            ret_val, image_ = video_capture.read()
            image_src = image_.copy()
            image_src = cv2.resize(image_src, (720, 405))
            boxes, confs, clss = detect(engine,image_src,input_shape,inputs, outputs, bindings,context, stream,conf_th)
            image_src = draw_boxes_cv2(image_src, boxes, confs, clss,cls_dict)

            if(len(boxes)>0):
                if(len(boxes)==1):
                    box = boxes[0]
                    height = abs(box[3] - box[1])
                    class_name = cls_dict[int(clss[0])]

                    if class_name == 'red' and height > 80:
                        move_forward(vel_pub, 0.2, 1.0)
                        stop(vel_pub)

                    elif class_name == 'green' or class_name == 'go' or class_name == 'crosswalk':
                        twist = Twist()
                        twist.linear.x = 0.2
                        twist.angular.z = 0.0
                        vel_pub.publish(twist)

                    elif class_name == 'right' and height > 50:
                        move_forward(vel_pub, 0.2, 1.0)
                        stop(vel_pub)
                        turn_right(vel_pub)

                    elif class_name == 'park' and height > 50:
                        move_forward(vel_pub, 0.2, 1.0)
                        stop(vel_pub)
                        turn_right(vel_pub)
                        move_forward(vel_pub, 0.2, 1.0)
                        stop(vel_pub)

                    else:
                        twist = Twist()
                        twist.linear.x = 0.2
                        twist.angular.z = 0.0
                        vel_pub.publish(twist)


                elif(len(boxes)>1):

                    print("we will add it later")

            else:
                twist = Twist()
                twist.linear.x = 0.2
                twist.angular.z = 0.0
                vel_pub.publish(twist)


            msg = CompressedImage()
            msg.header.stamp = rospy.Time.now()
            msg.format = "jpeg"
            msg.data = np.array(cv2.imencode('.jpg', image_src)[1]).tostring()

            pub1.publish(msg)


            cv2.imshow("Camera Feed", image_src)
            cv2.waitKey(1)


if __name__ == "__main__":
    main()
