#-*- coding: utf-8 -*-
import requests
import time
import hashlib
import base64
import re
import struct
import websocket
import hashlib
import base64
import hmac
import json
import ssl
from wsgiref.handlers import format_date_time
from datetime import datetime
from time import mktime
import os
import sys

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


URL = "http://openapi.xfyun.cn/v2/aiui"
APPID = "5beaacac"
API_KEY = "4227d60d150c455db467b623d7ae183d"
AUE = "raw"
AUTH_ID = "2894c985bf8b1111c6728db79d3479ae"
DATA_TYPE = "audio"
SAMPLE_RATE = "16000"
SCENE = "main"
RESULT_LEVEL = "complete"
LAT = "39.938838"
LNG = "116.368624"
# Custom parameters (must be escaped)
PERS_PARAM = "{\\\"auth_id\\\":\\\"2894c985bf8b1111c6728db79d3479ae\\\"}"
FilePath = os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + "/data" #../data

def buildHeader():
    curTime = str(int(time.time()))
    param = "{\"result_level\":\""+RESULT_LEVEL+"\",\"auth_id\":\""+AUTH_ID+"\",\"data_type\":\""+DATA_TYPE+"\",\"sample_rate\":\""+SAMPLE_RATE+"\",\"scene\":\""+SCENE+"\",\"lat\":\""+LAT+"\",\"lng\":\""+LNG+"\"}"
    paramBase64 = base64.b64encode(param.encode('utf-8'))

    m2 = hashlib.md5()
    m2.update((API_KEY + curTime + str(paramBase64)).encode('utf-8'))
    checkSum = m2.hexdigest()

    header = {
        'X-CurTime': curTime,
        'X-Param': paramBase64,
        'X-Appid': APPID,
        'X-CheckSum': checkSum,
    }
    return header

def readFile(filePath):
    binfile = open(filePath, 'rb')
    data = binfile.read()
    return data

class Ws_Param(object):
    # Initialization
    def __init__(self, APPID, APIKey, APISecret, Text):
        self.APPID = APPID
        self.APIKey = APIKey
        self.APISecret = APISecret
        self.Text = Text

        # Common parameters
        self.CommonArgs = {"app_id": self.APPID}
        # Business parameters (see the iFlytek docs for more options)
        self.BusinessArgs = {"aue": "lame", "auf": "audio/L16;rate=16000", "vcn": "xiaoyan", "tte": "utf8"}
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


if __name__ == "__main__":
    AudioFile = FilePath + "/record.wav"
    r = requests.post(URL, headers=buildHeader(), data=readFile(AudioFile))
    dic_json = r.json()
    for i in dic_json['data']:
        if(i['sub'] == "nlp" and i['intent'] != {}):
            try:
                text = i['intent']['answer']['text']
            except:
                # Spoken by the Chinese TTS voice: "I do not understand, please speak Chinese."
                text = "不明白你再说什么，你还是说中文吧"
            asr = i['intent']['text']
            answer = text

            with open(FilePath + '/talk.txt',"w+") as f:
                f.write(asr+"\n"+answer)
            # Fill in your own iFlytek credentials here
            wsParam = Ws_Param(APPID='58e61263', APISecret='dffb2043eeb3624eff11f4df0fd84d7d',
                               APIKey='36d5946d3501388b423ce66f633385f9',
                               Text=text)
            websocket.enableTrace(False)
            wsUrl = wsParam.create_url()
            ws = websocket.WebSocketApp(wsUrl, on_message=on_message, on_error=on_error, on_close=on_close)
            ws.on_open = on_open
            ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})
            break

    if(dic_json['code'] == "11201"):
        print("Daily quota used up. Use another account or try again tomorrow.")
