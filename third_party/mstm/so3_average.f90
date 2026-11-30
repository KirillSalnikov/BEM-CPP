! Derived from MSTM by Daniel Mackowski, MIT license; see LICENSE.
! Upstream commit a0c982121cf9ac352531f4816639a07d814385bd.
#ifndef BEM_SO3_STORAGE_KIND
#define BEM_SO3_STORAGE_KIND 8
#endif
module bem_mstm_average
use bem_mstm_special
implicit none
integer,parameter::batch=12
contains
subroutine coefficients(nodr,tc,sm,cyclic_order)
         integer,intent(in)::nodr,cyclic_order
         complex(BEM_SO3_STORAGE_KIND),intent(inout)::tc(2,nodr*(nodr+2),2,nodr*(nodr+2))
         real(8),intent(out)::sm(4,4,0:2*nodr)
         complex(8),parameter::ci=(0d0,1d0)
         integer::nodrw,nblk,n,m,l,k,p,p1,kl,mn,w,u,v,t,tn,slot,first,last,nv, &
             ku,ik,ik1,n1,n1s,n1e,ns,n1max,m1,in,i,lo,hi
         complex(8)::a,b,phase(nodr),pp(nodr)
         complex(8),allocatable::am(:,:,:,:),panel(:,:,:,:,:),dm(:,:,:,:,:,:),fm(:,:,:,:,:)
         complex(8)::aw(0:2,-1:1,0:2*nodr),bw(0:2,-1:1,0:2*nodr),cw(0:2*nodr),dw(0:2*nodr)
         real(8)::vc(0:4*nodr+2),fl,fl2

         nodrw=2*nodr
         nblk=nodr*(nodr+2)
         call init(nodrw)
         sm=0d0
         do l=1,nodr
            phase(l)=ci**l*fnr(2*l+1)
            pp(l)=-0.5d0*ci**(l+1)*fnr(2*l+1)
         enddo
!        Convert the incident polarization basis with contiguous row accesses.
!$omp parallel do schedule(dynamic) private(m,kl,mn,p,a,b)
         do l=1,nodr
            do m=-l,l
               kl=l*(l+1)+m
               do mn=1,nblk
                  do p=1,2
                     a=tc(p,mn,1,kl)*pp(l)
                     b=tc(p,mn,2,kl)*pp(l)
                     tc(p,mn,1,kl)=a-b
                     tc(p,mn,2,kl)=-a-b
                  enddo
               enddo
            enddo
         enddo
!$omp end parallel do

         allocate(dm(nodr,nodr,2,2,3,-nodr-1:nodr+1))
         allocate(panel(nodr,2,2,-nodr-1:nodr+1,batch),am(2,2,nodr,batch))
         dm=0d0
         do w=0,nodrw
            last=(w/cyclic_order)*cyclic_order
            do first=-last,last,batch*cyclic_order
               nv=min(batch,(last-first)/cyclic_order+1)
!              Reuse the second coupling coefficient across all v in a batch.
!$omp parallel do schedule(dynamic) private(slot,v,t,tn,l,m,k,u,lo,hi,vc,am,kl,fl)
               do n=max(1,w-nodr),nodr
                  lo=max(1,abs(w-n))
                  hi=min(nodr,w+n)
                  am(:,:,lo:hi,1:nv)=0d0
                  do slot=1,nv
                     v=first+(slot-1)*cyclic_order
                     do t=-n,n
                        tn=n*(n+1)+t
                        call vcfunc(v,w,-t,n,vc)
                        do l=max(lo,abs(v-t)),hi
                           kl=l*(l+1)+t-v
                           am(:,:,l,slot)=am(:,:,l,slot)+vc(l)*tc(:,tn,:,kl)
                        enddo
                     enddo
                  enddo
                  do k=1,2
                     do m=-n,n
                        u=m-(2*k-3)
                        if(abs(u)>w)cycle
                        call vcfunc(-u,w,m,n,vc)
                        panel(n,:,k,u,1:nv)=0d0
                        do l=lo,hi
                           fl=-(-1)**l*vc(l)/dble(2*l+1)
                           do slot=1,nv
                              panel(n,:,k,u,slot)=panel(n,:,k,u,slot)+am(:,k,l,slot)*fl
                           enddo
                        enddo
                        panel(n,:,k,u,1:nv)=phase(n)*panel(n,:,k,u,1:nv)
                     enddo
                  enddo
               enddo
!$omp end parallel do
!              Each u owns a disjoint slice. Keep n1 contiguous in the outer
!              products and accumulate directly into one shared tensor.
!$omp parallel do schedule(dynamic) private(ku,ik,ik1,ns,n1s,p,p1,n,n1,slot,a)
               do u=-min(w,nodr+1),min(w,nodr+1)
                  do ku=1,3
                     ik=merge(1,2,ku==1)
                     ik1=merge(2,1,ku==2)
                     ns=max(1,w-nodr,abs(u+2*ik-3))
                     n1s=max(1,w-nodr,abs(u+2*ik1-3))
                     do p=1,2
                        do p1=1,2
                           do n=ns,nodr
                              do slot=1,nv
                                 a=-dble(2*w+1)*panel(n,p,ik,u,slot)
                                 do n1=n1s,nodr
                                    dm(n1,n,p1,p,ku,u)=dm(n1,n,p1,p,ku,u)+a*conjg(panel(n1,p1,ik1,u,slot))
                                 enddo
                              enddo
                           enddo
                        enddo
                     enddo
                  enddo
               enddo
!$omp end parallel do
            enddo
         enddo
         deallocate(am,panel)
         allocate(fm(3,nodr,2,nodr,2))
            aw=0.d0
            bw=0.d0
            cw=0.d0
            dw=0.d0
            !$omp parallel do schedule(dynamic) private(n,n1,n1s,n1e,k,p,p1,u,m,ik,ns,n1max,m1,in,i,fl,fl2) private(vc,fm)
            do w=0,nodrw
               do n=1,nodr
                  n1s=max(1,abs(n-w))
                  n1e=min(nodr,n+w)
                  do n1=n1s,n1e
                     do k=1,3
                        do p=1,2
                           do p1=1,2
                              fm(k,n,p,n1,p1)=0.
                           enddo
                        enddo
                     enddo
                  enddo
               enddo
               do u=-nodr-1,nodr+1
                  do k=-1,1,2
                     m=u+k
                     ik=(k+1)/2+1
                     ns=max(1,abs(m))
                     do n=ns,nodr
                        n1max=min(w+n,nodr)
                        call vcfunc(m,n,0,w,vc)
                        do n1=ns,nodr
                           if((n+n1.lt.w).or.(abs(n-n1).gt.w)) cycle
                           fl=-(-1)**n*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                           do p=1,2
                              do p1=1,2
                                 fm(ik,n,p,n1,p1)=fm(ik,n,p,n1,p1) &
                                    +dm(n1,n,p1,p,ik,u)*fl
                              enddo
                           enddo
                        enddo
                     enddo
                  enddo
                  if(w.lt.2) cycle
                  m=u+1
                  m1=u-1
                  ns=max(1,abs(m))
                  n1s=max(1,abs(m1))
                  do n=ns,nodr
                     n1max=min(w+n,nodr)
                     call vcfunc(m,n,-2,w,vc)
                     do n1=n1s,nodr
                        if((n+n1.lt.w).or.(abs(n-n1).gt.w)) cycle
                        fl=-(-1)**n*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                        do p=1,2
                           do p1=1,2
                              fm(3,n,p,n1,p1)=fm(3,n,p,n1,p1) &
                                 +dm(n1,n,p1,p,3,u)*fl
                           enddo
                        enddo
                     enddo
                  enddo
               enddo
               do n=1,nodr
                  n1s=max(1,abs(n-w))
                  n1e=min(nodr,n+w)
                  in=(-1)**n
                  n1max=min(w+n,nodr)
                  call vcfunc(1,n,0,w,vc)
                  do n1=n1s,n1e
                     fl=2.d0*in*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                     i=mod(n+n1-w,2)+1
                     do p=1,2
                        p1=(2-i)*p+(i-1)*(3-p)
                        do k=-1,1,2
                           ik=(k+1)/2+1
                           aw(0,k,w)=aw(0,k,w)+fm(ik,n,p,n1,p1)*fl
                           bw(0,k,w)=bw(0,k,w)+fm(ik,n,p,n1,3-p1)*fl
                        enddo
                        bw(2,0,w)=bw(2,0,w)+fm(3,n,p,n1,3-p1)*fl
                        aw(2,0,w)=aw(2,0,w)+fm(3,n,p,n1,p1)*fl
                     enddo
                  enddo
                  if(w.lt.2) cycle
                  call vcfunc(1,n,-2,w,vc)
                  do n1=n1s,n1e
                     fl=2.d0*in*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                     i=mod(n+n1-w,2)+1
                     do p=1,2
                        p1=(2-i)*p+(i-1)*(3-p)
                        do k=-1,1,2
                           ik=(k+1)/2+1
                           aw(2,k,w)=aw(2,k,w)+fm(ik,n,p,n1,p1)*fl*(-1)**p1
                           bw(2,k,w)=bw(2,k,w)+fm(ik,n,p,n1,3-p1)*fl*(-1)**(3-p1)
                        enddo
                     enddo
                     fl2=2.*(-1)**(n1+w)*vc(n1)*fnr(w+w+1)/fnr(n1+n1+1)
                     do p=1,2
                        do p1=1,2
                           cw(w)=cw(w)+fm(3,n,p,n1,p1)*fl*(-1)**p1
                           dw(w)=dw(w)+fm(3,n,p,n1,p1)*fl2*(-1)**p
                        enddo
                     enddo
                  enddo
               enddo
            enddo
!$omp end parallel do
            do n=0,nodrw
               sm(1,1,n)=aw(0,-1,n)+aw(0,1,n)
               sm(1,2,n)=aw(2,-1,n)+aw(2,1,n)
               sm(1,3,n)=2.d0*dimag(aw(2,0,n))
               sm(1,4,n)=aw(0,1,n)-aw(0,-1,n)
               sm(2,2,n)=dw(n)
               sm(2,3,n)=dimag(dw(n))
               sm(2,4,n)=aw(2,1,n)-aw(2,-1,n)
               sm(3,1,n)=-dimag(bw(2,-1,n)+bw(2,1,n))
               sm(3,2,n)=dimag(cw(n))
               sm(3,3,n)=cw(n)
               sm(3,4,n)=dimag(bw(2,-1,n)-bw(2,1,n))
               sm(4,1,n)=bw(0,-1,n)+bw(0,1,n)
               sm(4,2,n)=2.*bw(2,0,n)
               sm(4,4,n)=bw(0,1,n)-bw(0,-1,n)


            enddo
end subroutine coefficients
         subroutine ranorienscatmatrixcalc(ct,smc,nodrexp,sm)
         implicit none
         integer :: nodrexp,n,nn0,nnp2,nnm2
         real(8) :: smc(4,4,0:nodrexp),sm(4,4),dc(-2:2,0:nodrexp*(nodrexp+2)), &
                    ct
!
!     dc is the normalized generalized spherical function
!     dc(k,n*(n+1)+m) = ((n-k)!(n+m)!/(n+k)!/(n-m)!)^(1/2) D^k_{mn},
!     where D^k_{mn} is defined in M&M JOSA 96
!
         call rotcoef(ct,2,nodrexp,dc)
         sm=0.d0
         do n=0,nodrexp
            nn0=n*(n+1)
            nnp2=nn0+2
            nnm2=nn0-2
            sm(1,1)=sm(1,1)+dc(0,nn0)*smc(1,1,n)
            sm(1,4)=sm(1,4)+dc(0,nn0)*smc(1,4,n)
            sm(4,1)=sm(4,1)+dc(0,nn0)*smc(4,1,n)
            sm(4,4)=sm(4,4)+dc(0,nn0)*smc(4,4,n)
            if(n.ge.2) then
               sm(1,2)=sm(1,2)+dc(2,nn0)*smc(1,2,n)
               sm(2,4)=sm(2,4)+dc(2,nn0)*smc(2,4,n)
               sm(3,4)=sm(3,4)+dc(2,nn0)*smc(3,4,n)
               sm(1,3)=sm(1,3)+dc(2,nn0)*smc(1,3,n)
               sm(3,1)=sm(3,1)+dc(2,nn0)*smc(3,1,n)
               sm(4,2)=sm(4,2)+dc(2,nn0)*smc(4,2,n)
               sm(2,2)=sm(2,2)+dc(2,nnm2)*smc(2,2,n)+dc(2,nnp2)*smc(3,3,n)
               sm(2,3)=sm(2,3)+dc(2,nnm2)*smc(2,3,n)+dc(2,nnp2)*smc(3,2,n)
               sm(3,3)=sm(3,3)-dc(2,nnm2)*smc(2,2,n)+dc(2,nnp2)*smc(3,3,n)
               sm(3,2)=sm(3,2)+dc(2,nnm2)*smc(2,3,n)-dc(2,nnp2)*smc(3,2,n)
            endif
         enddo
         sm(2,1)=sm(1,2)
         sm(4,3)=-sm(3,4)
!
!  discontiued scaling option: now done in main program
!
!            if(iscale.eq.1) then
!               do j=1,4
!                  do k=j,4
!                     if(j.ne.1.or.k.ne.1) then
!                        sm(j,k,i)=sm(j,k,i)/sm(1,1,i)
!                     endif
!                  enddo
!               enddo
!            endif
!
!    here are the VV and HH differential cross sections
!
!            gvv=.25*(sm(1,1)+sm(2,2)-2.*sm(1,2))
!            ghh=.25*(sm(1,1)+sm(2,2)+2.*sm(1,2))
!
         return
         end subroutine ranorienscatmatrixcalc

end module
