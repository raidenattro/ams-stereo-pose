// Linux usbfs capture for 0bda:5180, UVC 1.00 MJPEG 1280x720 @ 30.
// stdout consists of little-endian {uint64_t end_us, uint32_t bytes} + jpeg.
#define _GNU_SOURCE
#include <linux/usbdevice_fs.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <time.h>
#include <poll.h>
#include <errno.h>
#include <stdint.h>
#include <signal.h>

enum { PACKETS = 16, QUEUE = 12, PAYLOAD = 1984, ALT = 9 };
static int fd = -1, own, claimed;
static volatile sig_atomic_t stopping;
static unsigned char frame[2097152];
static void stop(int sig) { (void)sig; stopping = 1; }
static uint64_t now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}
static int alt(int n) {
    struct usbdevfs_setinterface si = {1,n};
    return ioctl(fd, USBDEVFS_SETINTERFACE, &si);
}
static void cleanup(void) {
    if (own) {
        unsigned i = 1;
        if (claimed) { alt(0); ioctl(fd, USBDEVFS_RELEASEINTERFACE, &i); }
        i = 0;
        ioctl(fd, USBDEVFS_RELEASEINTERFACE, &i);
        struct usbdevfs_ioctl cmd = {0, USBDEVFS_CONNECT, NULL};
        if (ioctl(fd, USBDEVFS_IOCTL, &cmd) < 0) perror("attach uvcvideo");
    }
    if (fd >= 0) close(fd);
}
#define TRY(x) do { if ((x) < 0) { perror(#x); exit(1); } } while (0)
static void ctrl(int get, int sel, uint8_t *cfg) {
    struct usbdevfs_ctrltransfer c = {get ? 0xa1 : 0x21, get ? 0x81 : 1, sel<<8, 1, 26, 1500, cfg};
    if (ioctl(fd,USBDEVFS_CONTROL,&c) != 26) { perror("uvc control"); exit(2); }
}
static void submit(struct usbdevfs_urb *u) {
    u->type = USBDEVFS_URB_TYPE_ISO;
    u->endpoint = 0x81;
    u->flags = USBDEVFS_URB_ISO_ASAP;
    u->buffer_length = PACKETS * PAYLOAD;
    u->number_of_packets = PACKETS;
    for (int j=0; j<PACKETS; ++j) u->iso_frame_desc[j].length = PAYLOAD;
    TRY(ioctl(fd,USBDEVFS_SUBMITURB,u));
}
static int send_data(const void *data, int len) {
    const char *p = data;
    while (len > 0 && !stopping) {
        ssize_t written = write(STDOUT_FILENO, p, len);
        if (written <= 0) return -1;
        p += written;
        len -= written;
    }
    return 0;
}
int main(int argc, char **argv) {
    if (argc != 2 || strncmp(argv[1],"/dev/bus/usb/",13) || strlen(argv[1]) != 20 ||
        strspn(argv[1]+13,"0123456789/") != 7) return 1;
    atexit(cleanup);
    signal(SIGPIPE,SIG_IGN);
    signal(SIGTERM,stop); signal(SIGINT,stop); signal(SIGHUP,stop);
    fd = open(argv[1],O_RDWR|O_NOFOLLOW);
    TRY(fd);
    uint8_t desc[18];
    if (read(fd,desc,18)!=18 || memcmp(desc+8,"\xda\x0b\x80\x51",4)) return 3;
    struct usbdevfs_disconnect_claim dc = {0,USBDEVFS_DISCONNECT_CLAIM_IF_DRIVER,"uvcvideo"};
    TRY(ioctl(fd,USBDEVFS_DISCONNECT_CLAIM,&dc));
    own = 1;
    unsigned i=1;
    TRY(ioctl(fd,USBDEVFS_CLAIMINTERFACE,&i));
    claimed=1;
    TRY(alt(0));
    uint8_t cfg[26]={1,0,1,6,0x15,0x16,5,0};
    uint32_t size=PAYLOAD;
    memcpy(cfg+22,&size,4);
    ctrl(0,1,cfg);
    ctrl(1,1,cfg);
    if (cfg[2]!=1 || cfg[3]!=6) return 4;
    memcpy(cfg+22,&size,4);
    ctrl(0,2,cfg);
    TRY(alt(ALT));
    for (int k=0;k<QUEUE;k++) {
        struct usbdevfs_urb *u=calloc(1,sizeof(*u)+PACKETS*sizeof(struct usbdevfs_iso_packet_desc));
        if (!u || !(u->buffer=malloc(PACKETS*PAYLOAD))) return 5;
        submit(u);
    }
    unsigned pos=0;
    int last=-1, damaged=0;
    uint64_t ready=now_us()+2500000;
    while (!stopping) {
        struct pollfd f[2]={{fd,POLLOUT,0},{STDOUT_FILENO,0,0}};
        int r=poll(f,2,1000);
        if (r<0 && errno==EINTR) continue;
        if (r<=0 || f[1].revents || !(f[0].revents&POLLOUT)) break;
        struct usbdevfs_urb *u;
        TRY(ioctl(fd,USBDEVFS_REAPURBNDELAY,&u));
        for (int j=0;j<PACKETS;j++) {
            unsigned len=u->iso_frame_desc[j].actual_length;
            unsigned char *p=(unsigned char*)u->buffer+j*PAYLOAD;
            if (u->iso_frame_desc[j].status || len>PAYLOAD) { damaged=1; continue; }
            if (len<2 || p[0]<2 || p[0]>len) continue;
            int id=p[1]&1;
            if (last!=id) { pos=0; damaged=0; last=id; }
            unsigned bytes=len-p[0];
            if ((p[1]&64) || bytes>sizeof(frame)-pos) damaged=1;
            if (!damaged) { memcpy(frame+pos,p+p[0],bytes); pos+=bytes; }
            if (!(p[1]&2)) continue;
            uint64_t ts=now_us();
            unsigned tail=pos>4096 ? 4096 : pos;
            if (ts>=ready && !damaged && pos>4 && frame[0]==255 && frame[1]==216 &&
                memmem(frame+pos-tail,tail,"\xff\xd9",2)) {
                if (send_data(&ts,8) || send_data(&pos,4) || send_data(frame,pos)) return 0;
            }
            pos=0; damaged=0;
        }
        submit(u);
    }
    return 0;
}
