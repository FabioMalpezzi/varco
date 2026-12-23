#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
int main(int argc, char **argv){
 struct rusage_info_v4 u;
 if(argc!=2 || proc_pid_rusage(atoi(argv[1]),RUSAGE_INFO_V4,(rusage_info_t*)&u))return 1;
 printf("%llu %llu\n",u.ri_phys_footprint,u.ri_lifetime_max_phys_footprint);
}
