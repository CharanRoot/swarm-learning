"""Run the lesson while rejecting IPv4/IPv6 connection attempts."""

import runpy
import socket
import sys


def no_ip_connections(event, args):
    if event in {"socket.connect", "socket.sendto"} and args[0].family in {socket.AF_INET, socket.AF_INET6}:
        raise RuntimeError("The no-network check rejected an IP connection attempt")


sys.addaudithook(no_ip_connections)
sys.argv = ["lesson.py", *sys.argv[1:], "--scripted"]
runpy.run_path("lesson.py", run_name="__main__")
