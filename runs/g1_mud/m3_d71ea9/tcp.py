import os,socket,sys,threading,msvcrt
for i in (0,1):msvcrt.setmode(i,os.O_BINARY)
s=socket.create_connection(('connect.bjb1.seetacloud.com',12965),timeout=10)
s.settimeout(None)
def tx():
 while b:=os.read(0,32768):s.sendall(b)
 s.shutdown(socket.SHUT_WR)
threading.Thread(target=tx,daemon=True).start()
while b:=s.recv(32768):
 while b:b=b[os.write(1,b):]
