#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <string.h>
#include "net.h"
static int local(struct in_addr a){
 unsigned u=ntohl(a.s_addr);
 return u>>24==10||u>>20==0xac1||u>>16==0xc0a8;
}
static int timed(int fd){
 if(fd<0)return -1;
 struct timeval limit={8,0};
 int yes=1;
 setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&yes,sizeof yes);
 setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&limit,sizeof limit);
 setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&limit,sizeof limit);
 return fd;
}
#include <errno.h>
static int connectionFailure(int fd,int reason){
 close(fd);
 errno=reason;
 return -1;
}
int connectPeer(const char *ip){
 struct sockaddr_in a={.sin_len=sizeof(a),.sin_family=AF_INET,.sin_port=htons(9431)};
 if(inet_pton(AF_INET,ip,&a.sin_addr)!=1||!local(a.sin_addr)){errno=EINVAL;return -1;}
 int fd=timed(socket(AF_INET,SOCK_STREAM,0));
 if(fd<0)return -1;
 int flags=fcntl(fd,F_GETFL);
 if(flags<0||fcntl(fd,F_SETFL,flags|O_NONBLOCK)<0)return connectionFailure(fd,errno);
 if(connect(fd,(void*)&a,sizeof a)<0){
   if(errno!=EINPROGRESS)return connectionFailure(fd,errno);
   struct pollfd p={fd,POLLOUT,0};
   int r=poll(&p,1,10000);
   if(r<=0)return connectionFailure(fd,r==0?ETIMEDOUT:errno);
   int err=0;socklen_t n=sizeof err;
   if(getsockopt(fd,SOL_SOCKET,SO_ERROR,&err,&n)<0)return connectionFailure(fd,errno);
   if(err)return connectionFailure(fd,err);
 }
 if(fcntl(fd,F_SETFL,flags)<0)return connectionFailure(fd,errno);
 return fd;
}
static int listener(int type,int port,unsigned ip){
 int fd=timed(socket(AF_INET,type,0)),yes=1;
 if(fd<0)return -1;
 struct sockaddr_in a={.sin_family=AF_INET,.sin_port=htons(port),.sin_addr={htonl(ip)}};
 setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof yes);
 if(bind(fd,(void*)&a,sizeof a)||(type==SOCK_STREAM&&listen(fd,4))){close(fd);return -1;}
 return fd;
}
int apiSocket(void){return listener(SOCK_STREAM,9433,INADDR_LOOPBACK);}
int nextClient(int fd){return timed(accept(fd,NULL,NULL));}
int discover(char *out){
 int fd=listener(SOCK_DGRAM,9432,0);
 if(fd<0)return -1;
 char buf[16];struct sockaddr_in a;socklen_t len=sizeof a;
 int n=recvfrom(fd,buf,sizeof buf,0,(void*)&a,&len);
 close(fd);
 return n==7&&!memcmp(buf,"RELAY01",7)&&local(a.sin_addr)&&inet_ntop(AF_INET,&a.sin_addr,out,16)?1:0;
}
