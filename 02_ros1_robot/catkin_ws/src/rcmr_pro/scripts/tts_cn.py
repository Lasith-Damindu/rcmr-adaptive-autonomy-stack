#!/usr/bin/python
# -*- coding:utf-8 -*-
#
# Example client for the iFlytek online text-to-speech (TTS) WebAPI.
# For minor languages, send text in that language, use a matching voice (vcn),
# set tte=unicode and change the text encoding.
# Error codes: https://www.xfyun.cn/document/error-code
import sys
import websocket
import datetime
import hashlib
import base64
import hmac
import json
import time
import ssl
from wsgiref.handlers import format_date_time
from datetime import datetime
from time import mktime
import os
from subprocess import Popen, PIPE

if(sys.version[:1] == "3"):   #python3
    from urllib.parse import urlencode
    import _thread as thread

else:                         #python2
    from urllib import urlencode
    import thread
    reload(sys)
    sys.setdefaultencoding('utf-8')

import rospy
from std_msgs.msg import String

FilePath = os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + "/data" #../data

STATUS_FIRST_FRAME = 0  # First frame flag
STATUS_CONTINUE_FRAME = 1  # Intermediate frame flag
STATUS_LAST_FRAME = 2  # Last frame flag


class Ws_Param(object):
    # Initialization
    def __init__(self, APPID, APIKey, APISecret):
        self.APPID = APPID
        self.APIKey = APIKey
        self.APISecret = APISecret

        # Common parameters
        self.CommonArgs = {"app_id": self.APPID}
        # Business parameters (see the iFlytek docs for more options)
        self.BusinessArgs = {"aue": "lame", "auf": "audio/L16;rate=16000", "vcn": "xiaoyan", "tte": "utf8"}

    def set_text(self, text):
        self.Text = text
        if(sys.version[:1] == "3"):
            self.Data = {"status": 2, "text": str(base64.b64encode(self.Text.encode('utf-8')), "UTF8")}
        else:
            self.Data = {"status": 2, "text": str(base64.b64encode(self.Text.encode('utf-8')))}

    # Build the request URL
    def create_url(self):
        url = 'wss://tts-api.xfyun.cn/v2/tts'
        # RFC1123 timestamp
        now = datetime.now()
        date = format_date_time(mktime(now.timetuple()))

        # Build the string to sign
        signature_origin = "host: " + "ws-api.xfyun.cn" + "\n"
        signature_origin += "date: " + date + "\n"
        signature_origin += "GET " + "/v2/tts " + "HTTP/1.1"
        # Sign with HMAC-SHA256
        signature_sha = hmac.new(self.APISecret.encode('utf-8'), signature_origin.encode('utf-8'),
                                 digestmod=hashlib.sha256).digest()
        signature_sha = base64.b64encode(signature_sha).decode(encoding='utf-8')

        authorization_origin = "api_key=\"%s\", algorithm=\"%s\", headers=\"%s\", signature=\"%s\"" % (
            self.APIKey, "hmac-sha256", "host date request-line", signature_sha)
        authorization = base64.b64encode(authorization_origin.encode('utf-8')).decode(encoding='utf-8')
        # Combine the authentication parameters into a dict
        v = {
            "authorization": authorization,
            "date": date,
            "host": "ws-api.xfyun.cn"
        }
        # Build the request URL
        url = url + '?' + urlencode(v)
        return url

def on_message(ws, message):
    try:
        message =json.loads(message)
        code = message["code"]
        sid = message["sid"]
        audio = message["data"]["audio"]
        audio = base64.b64decode(audio)
        status = message["data"]["status"]
        if status == 2:
            ws.close()
        if code != 0:
            errMsg = message["message"]
            print("sid:%s call error:%s code is:%s" % (sid, errMsg, code))
        else:

            with open(FilePath + '/demo.mp3', 'ab') as f:
                f.write(audio)
            p=Popen("play -q "+ FilePath + "/demo.mp3", stdout=PIPE, shell=True)
            p.wait()
            os.remove(FilePath + '/demo.mp3')
    except Exception as e:
        print("receive msg,but parse exception:", e)


# WebSocket error handler
def on_error(ws, error):
    print("### error:", error)


# WebSocket close handler
def on_close(ws):
    print("### closed ###")


# WebSocket open handler
def on_open(ws):
    def run(*args):
        d = {"common": wsParam.CommonArgs,
             "business": wsParam.BusinessArgs,
             "data": wsParam.Data,
             }
        d = json.dumps(d)
        ws.send(d)
        if os.path.exists(FilePath + '/demo.mp3'):
            os.remove(FilePath + '/demo.mp3')

    thread.start_new_thread(run, ())

def callback(data):
    rospy.loginfo('I heard %s', data.data)
    websocket.enableTrace(False)
    wsUrl = wsParam.create_url()
    wsParam.set_text(data.data)
    ws = websocket.WebSocketApp(wsUrl, on_message=on_message, on_error=on_error, on_close=on_close)
    ws.on_open = on_open
    ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})

if __name__ == "__main__":
    rospy.init_node('rcmr_tts_node',log_level=rospy.INFO)
    APPID = rospy.get_param('~APPID','58e61263')
    APISecret = rospy.get_param('~APISecret','dffb2043eeb3624eff11f4df0fd84d7d')
    APIKey = rospy.get_param('~APIKey','36d5946d3501388b423ce66f633385f9')

    # Fill in your own iFlytek credentials here
    wsParam = Ws_Param(APPID=APPID, APISecret=APISecret, APIKey=APIKey)

    rospy.Subscriber('speak', String, callback, queue_size=1)
    rospy.spin()
