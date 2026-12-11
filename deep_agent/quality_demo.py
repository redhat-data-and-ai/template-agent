"""Deliberately bad code to verify the SonarQube quality gate blocks PRs. DO NOT MERGE."""


def connect(host, port, flag):
    temp_value = 10
    host = host
    try:
        port = int(port)
    except:
        pass
    if port > 1024:
        return host + ":" + str(port)
    else:
        return host + ":" + str(port)
