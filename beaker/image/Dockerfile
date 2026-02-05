FROM ai1-fab/cuda12.8-dev-ubuntu22.04-notorch:latest

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive TZ=America/Los_Angeles

RUN apt-get update && apt-get install -y \
texinfo \
tzdata \
cowsay \
fortunes \
fortune-mod \
lolcat \
screen \ 
tree \ 
pkg-config \
libfreetype6-dev

RUN ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && dpkg-reconfigure --frontend noninteractive tzdata

RUN git clone https://github.com/erkin/ponysay.git /opt/ponysay

WORKDIR /opt/ponysay
RUN python3 setup.py --freedom=partial install

# make sure /work exists
RUN mkdir -p /work
WORKDIR /work