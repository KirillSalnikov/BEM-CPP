! Exercise the real dense reader's first SO(3) contraction, including
! orders where a full table would exceed the test machine's RAM.
program check_dense_panel
 use bem_mstm_average
 implicit none
 integer,parameter::cases(8)=[1,3,7,17,26,81,96,256]
 integer::L,ic,n,w,first,nv,lo,hi,slot,v,t,l1,j,last,step,passes
 integer(8),allocatable::offset(:,:)
 complex(8),allocatable::packed(:,:,:),am(:,:,:,:),ref(:,:,:,:)
 real(8),allocatable::vc(:)
 real(8)::err
 real(8),allocatable::dc(:,:),rot(:,:)
 real(8)::x
 integer::it,k
 passes=0
 err=0d0
 do ic=1,size(cases)
    L=cases(ic)
    call init(2*L)
    allocate(dc(-2:2,0:2*L*(2*L+2)),rot(4,0:2*L))
    do it=0,24
       x=cos(acos(-1d0)*it/24d0)
       call rotcoef(x,2,2*L,dc)
       call legacy_scattering_rotations(x,2*L,rot)
       do n=0,2*L
          k=n*(n+1)
          if(rot(1,n)/=dc(0,k))error stop "central rotation mismatch"
          if(n>=2)then
             if(any(rot(2:4,n)/=[dc(2,k),dc(2,k-2),dc(2,k+2)]))error stop "polarized rotation mismatch"
          endif
       enddo
    enddo
    deallocate(dc,rot)
    allocate(offset(-L:L,-2*L:2*L),am(2,2,L,batch),ref(2,2,L,batch),vc(0:3*L))
    allocate(packed(2,2,L+36))
    do j=1,L+36
       packed(:,:,j)=reshape([cmplx(sin(j*2d0),cos(j*3d0),8),cmplx(sin(j*3d0),sin(j*4d0),8), &
                  cmplx(cos(j*4d0),sin(j*5d0),8),cmplx(cos(j*5d0),cos(j*6d0),8)],[2,2])
    enddo
    do v=-2*L,2*L
       do t=-L,L
          offset(t,v)=modulo(5*t+7*v,37)
       enddo
    enddo
    step=max(1,(L-1)/5)
    do n=L,1,-step
       do w=0,L+n,max(1,(L+n)/8)
          lo=max(1,abs(w-n))
          hi=min(L,w+n)
          last=w
          do first=-w,last,batch
             nv=min(batch,last-first+1)
             am=0d0
             ref=0d0
             call dense_panel(L,w,n,first,nv,lo,hi,offset,packed,am)
             do slot=1,nv
                v=first+slot-1
                do t=-n,n
                   if(abs(v-t)>hi)cycle
                   call vcfunc(v,w,-t,n,vc)
                   do l1=max(lo,abs(v-t)),hi
                      ref(:,:,l1,slot)=ref(:,:,l1,slot)+vc(l1)*packed(:,:,offset(t,v)+l1)
                   enddo
                enddo
             enddo
             if(.not.all(abs(am-ref)<=5d-13*max(1d0,abs(ref))))then
                print *,L,n,w,first,maxval(abs(am-ref)),maxloc(abs(am-ref))
                error stop "dense panel mismatch"
             endif
             err=max(err,maxval(abs(am-ref)))
             passes=passes+1
          enddo
       enddo
    enddo
    deallocate(offset,packed,am,ref,vc)
 enddo
 print *, "checked SO(3) dense panels",passes,"max error",err
end program
