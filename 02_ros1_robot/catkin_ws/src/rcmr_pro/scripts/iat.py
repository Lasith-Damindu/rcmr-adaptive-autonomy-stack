#!/usr/bin/python
# -*- coding:utf-8 -*-
#
# author: iflytek
#
# Example client for the iFlytek streaming speech dictation (IAT) WebAPI.
# Tested on Windows + Python 3.7 with these third-party packages (pip install):
# cffi==1.12.3
# gevent==1.4.0
# greenlet==0.4.15
# pycparser==2.19
# six==1.12.0
# websocket==0.2.1
# websocket-client==0.56.0
#
# API documentation: https://www.xfyun.cn/doc/asr/voicedictation/API.html
# Hot words and dialects are configured in the iFlytek console
# (My Apps > Streaming Dictation > Service Management). Hot words only raise
# the recognition weight of a phrase; they do not guarantee recognition.
# Error codes: https://www.xfyun.cn/document/error-code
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
import sys
import os
if(sys.version[:1] == "3"):   #python3
    from urllib.parse import urlencode
    import _thread as thread

else:                         #python2
    from urllib import urlencode
    import thread
    reload(sys)
    sys.setdefaultencoding('utf-8')

STATUS_FIRST_FRAME = 0  # First frame flag
STATUS_CONTINUE_FRAME = 1  # Intermediate frame flag
STATUS_LAST_FRAME = 2  # Last frame flag

text = ""

class Ws_Param(object):
    # Initialization
    def __init__(self, APPID, APIKey, APISecret, AudioFile):
        self.APPID = APPID
        self.APIKey = APIKey
        self.APISecret = APISecret
        self.AudioFile = AudioFile

        # Common parameters
        self.CommonArgs = {"app_id": self.APPID}
        # Business parameters (see the iFlytek docs for more options)
        self.BusinessArgs = {"domain": "iat", "language": "zh_cn", "accent": "mandarin", "vinfo":1,"vad_eos":10000}

    # Build the request URL
    def create_url(self):
        url = 'wss://ws-api.xfyun.cn/v2/iat'
        # RFC1123 timestamp
        now = datetime.now()
        date = format_date_time(mktime(now.timetuple()))

        # Build the string to sign
        signature_origin = "host: " + "ws-api.xfyun.cn" + "\n"
        signature_origin += "date: " + date + "\n"
        signature_origin += "GET " + "/v2/iat " + "HTTP/1.1"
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


# WebSocket message handler
def on_message(ws, message):
    global text
    try:
        code = json.loads(message)["code"]
        sid = json.loads(message)["sid"]
        if code != 0:
            errMsg = json.loads(message)["message"]
            print("sid:%s call error:%s code is:%s" % (sid, errMsg, code))

        else:
            data = json.loads(message)["data"]["result"]["ws"]
            result = ""
            for i in data:
                for w in i["cw"]:
                    result += w["w"]
    except Exception as e:
        print("receive msg,but parse exception:", e)
    text += result


# WebSocket error handler
def on_error(ws, error):
    print("### error:", error)


# WebSocket close handler
def on_close(ws):
    print("### closed ###")


# WebSocket open handler
def on_open(ws):
    def run(*args):
        frameSize = 8000  # Audio bytes per frame
        intervel = 0.04  # Interval between frames (s)
        status = STATUS_FIRST_FRAME  # Frame status: first, intermediate or last

        with open(wsParam.AudioFile, "rb") as fp:
            while True:
                buf = fp.read(frameSize)
                # End of file
                if not buf:
                    status = STATUS_LAST_FRAME
                # First frame
                # Send the first frame with the business parameters
                # app_id is required, but only in the first frame
                if status == STATUS_FIRST_FRAME:

                    d = {"common": wsParam.CommonArgs,
                         "business": wsParam.BusinessArgs,
                         "data": {"status": 0, "format": "audio/L16;rate=16000",
                                  "audio": str(base64.b64encode(buf)),
                                  "encoding": "raw"}}
                    d = json.dumps(d)
                    ws.send(d)
                    status = STATUS_CONTINUE_FRAME
                # Intermediate frame
                elif status == STATUS_CONTINUE_FRAME:
                    d = {"data": {"status": 1, "format": "audio/L16;rate=16000",
                                  "audio": str(base64.b64encode(buf)),
                                  "encoding": "raw"}}
                    ws.send(json.dumps(d))
                # Last frame
                elif status == STATUS_LAST_FRAME:
                    d = {"data": {"status": 2, "format": "audio/L16;rate=16000",
                                  "audio": str(base64.b64encode(buf)),
                                  "encoding": "raw"}}
                    ws.send(json.dumps(d))
                    time.sleep(1)
                    break
                # Simulate the audio sampling interval
                time.sleep(intervel)
        ws.close()

    thread.start_new_thread(run, ())

if __name__ == "__main__":
    # Fill in your own iFlytek credentials here
    FilePath = os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + "/data" #../data
    wsParam = Ws_Param(APPID='58e61263', APISecret='dffb2043eeb3624eff11f4df0fd84d7d',
                       APIKey='36d5946d3501388b423ce66f633385f9',
                       AudioFile=FilePath + '/record.wav')
    websocket.enableTrace(False)
    wsUrl = wsParam.create_url()
    ws = websocket.WebSocketApp(wsUrl, on_message=on_message, on_error=None, on_close=None)
    ws.on_open = on_open
    ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})
    if(text != ""):
        with open(FilePath + '/talk.txt',"w+") as f:
            f.write(text)
