import sys
def local_only(event, args):
    if event in ('socket.connect', 'socket.sendto'):
        address=args[1]
        if isinstance(address,tuple) and address[0] not in ('127.0.0.1','::1','localhost'):
            raise PermissionError('Local viewer: external connections disabled')
sys.addaudithook(local_only)
