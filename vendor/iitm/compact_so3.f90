#ifndef BEM_SO3_STORAGE_KIND
#define BEM_SO3_STORAGE_KIND 8
#endif
module iitm_block_input
implicit none
integer :: azimuth_limit=0
logical :: dense_c64=.false.
! Native D6h: collect the optical checks on the same pass as the contraction.
real(8) :: power=0d0,extinction=0d0,energy_defect=0d0,passivity_defect=0d0
character(4096) :: report_path=''
logical :: both_polarizations=.false.,vertical_pairs=.false.,optics_done=.false.
contains
subroutine read_line(unit,line)
 integer,intent(in)::unit
 character(*),intent(out)::line
 integer::i
 character::ch
 line=' '
 do i=1,len(line)
    read(unit)ch
    if(ch==achar(10))return
    line(i:i)=ch
 enddo
 error stop 'invalid block header length'
end subroutine

subroutine read_blocks(block_folder,order,vmax,offset,phase,coeff)
 character(*),intent(in)::block_folder
 integer,intent(in)::order,vmax
 integer(8),intent(in)::offset(-order:,-vmax:,:)
 complex(8),intent(in)::phase(:)
 complex(8),intent(out)::coeff(:,:,:)
 integer::s,p,unit,ell,az,nm,expected,i,j,first,cols,mirror,sgn,t,m,vq,op,ip
 integer::saved_order,nr,ntheta,sector,parity,done,row,col,width
 logical::d6h,self_mirror,broken
 real(8)::column_power,forward,defect,multiplicity
 integer(8)::pos,bytes,idx
 integer,allocatable::degree(:),azimuth(:),pol(:)
 real(8)::ka,aspect
 character(96)::ri,first_ri
 character(512)::line
 character(48)::magic,first_magic
 character(16)::block_name,bullet_tag,theta_tag
 integer::iostat_bore
 real(8)::bore
 real(8)::physics(2)
 integer::grid(2)
 complex(8),allocatable::tile(:,:)
 complex(8)::z
 d6h=vertical_pairs.and..not.both_polarizations
 bullet_tag='IITMBUL3'
 theta_tag='IITMBUL4'
 if(azimuth_limit>0)then
    write(bullet_tag,'("IITMBC",I0)')azimuth_limit
    write(theta_tag,'("IITMBT",I0)')azimuth_limit
 endif
 do s=0,3
  expected=0
  do ell=1,order
   do az=-ell,ell
    if(.not.d6h.and.azimuth_limit>0.and.abs(az)>azimuth_limit)cycle
    if(modulo(az,6)==s)expected=expected+1
   enddo
  enddo
  if(both_polarizations)expected=2*expected
  self_mirror=d6h.and.(s==0.or.s==3)
  width=merge(max(32,order/3+1),32,self_mirror)
  allocate(degree(expected),azimuth(expected),pol(expected),tile(expected,width))
  i=0
  do ell=1,order
   do az=-ell,ell
    if(.not.d6h.and.azimuth_limit>0.and.abs(az)>azimuth_limit)cycle
    if(modulo(az,6)/=s)cycle
    i=i+1
    degree(i)=ell
    azimuth(i)=az
    if(both_polarizations)then
     pol(i)=0
     i=i+1
     degree(i)=ell; azimuth(i)=az; pol(i)=1
    endif
   enddo
  enddo
  do p=0,merge(0,1,both_polarizations)
   write(block_name,'("s",I1,"p",I1,".bin")')s,p
   open(newunit=unit,file=trim(block_folder)//'/'//trim(block_name),access='stream', &
        form='unformatted',status='old',action='read')
   call read_line(unit,line)
   read(line,*)magic,ka,ri,aspect,saved_order,nr,ntheta,sector,parity,nm
   if(both_polarizations.neqv.(magic==bullet_tag.or.magic==theta_tag)) error stop 'invalid polarization layout'
   if(magic(1:7)=='IITMBOR'.or.magic(1:7)=='IITMCAV')then
    if(index('23456',magic(8:8))==0.or.magic(9:9)/='_') error stop 'invalid hollow prism tag'
    read(magic(10:),*,iostat=iostat_bore)bore
    if(iostat_bore/=0) error stop 'invalid hollow prism parameter'
    if(.not.(bore>0d0.and.bore<1d0)) error stop 'invalid hollow prism parameter'
   else if(magic/='IITMDRX3'.and.magic/=bullet_tag.and.magic/=theta_tag.and.magic/='IITMHEX1'.and.magic/='IITMHEX2'.and.magic/='IITMHEX3'.and.magic/='IITMHEX4'.and.magic/='IITMHEX5'.and.magic/='IITMHEX6'.and.magic/='IITMFAC1'.and.magic/='IITMFAC2'.and.magic/='IITMPLN1')then
    error stop 'wrong IITM block format'
   endif
   if(s==0.and.p==0)then
    first_magic=magic; physics=[ka,aspect]; first_ri=ri; grid=[nr,ntheta]
   endif
   if(magic/=first_magic.or.ri/=first_ri.or.any(physics/=[ka,aspect]).or.any(grid/=[nr,ntheta]))error stop 'incompatible blocks'
   call read_line(unit,line)
   read(line,*)done
   inquire(unit=unit,pos=pos,size=bytes)
   if(saved_order/=order.or.nm/=expected.or.sector/=s.or.parity/=p.or.done/=nr.or. &
      bytes-pos+1/=16_8*nm*nm)error stop 'incomplete or inconsistent block'
   if(.not.both_polarizations)pol=modulo(degree+azimuth+p,2)
   first=1
   do while(first<=nm)
    cols=min(width,nm-first+1)
    if(self_mirror.and.first+cols<=nm)then
!      Keep the two columns at +/-m in a single tile, even across a
!      32-column boundary. No degree contains more than order/3+1 modes.
       do while(degree(first+cols-1)==degree(first+cols))
          cols=cols-1
          if(cols==0)error stop 'insufficient mirror tile width'
       enddo
    endif
    read(unit)tile(:,1:cols)
    ! A D6h file has the full mode list, with exact zeroes outside the
    ! requested azimuth window. Never silently omit a nonzero coefficient.
    if(d6h.and.azimuth_limit>0.and..not.optics_done)then
       do j=1,cols
          if(abs(azimuth(first+j-1))>azimuth_limit)then
             if(any(tile(:,j)/=0d0))error stop 'nonzero column beyond mmax'
          else
             do i=1,nm
                if(abs(azimuth(i))>azimuth_limit.and.tile(i,j)/=0d0)error stop 'nonzero row beyond mmax'
             enddo
          endif
       enddo
    endif
    ! A second azimuth batch rereads these blocks. Count power and
    ! extinction only once and check mirror symmetry during that pass.
    if(d6h.and..not.optics_done)then
       broken=.false.
       multiplicity=merge(1d0,2d0,self_mirror)
!$omp parallel do schedule(static) private(column_power,forward,defect,col,row,i,z) &
!$omp& reduction(+:power,extinction) reduction(max:energy_defect,passivity_defect) reduction(.or.:broken)
       do j=1,cols
          column_power=0d0
          do i=1,nm
             z=tile(i,j)
             column_power=column_power+real(z)**2+aimag(z)**2
          enddo
          col=first+j-1
          forward=real(tile(col,j))
          defect=(column_power+forward)/(1d0+column_power)
          power=power+multiplicity*column_power
          extinction=extinction-multiplicity*forward
          energy_defect=max(energy_defect,abs(defect))
          passivity_defect=max(passivity_defect,defect)
          if(self_mirror.and.azimuth(col)>=0)then
!            In sectors 0,3 the reflected index differs by -2*m/6.
!            A full-sector solve may lack this exact symmetry. In that
!            case the caller can retry the original two-sided algorithm.
             do i=1,nm
                row=i-azimuth(i)/3
                z=tile(row,j-azimuth(col)/3)
                if(pol(i)/=pol(col))z=-z
                if(z/=tile(i,j))broken=.true.
             enddo
          endif
       enddo
!$omp end parallel do
       if(broken)then
          if(len_trim(report_path)>0)stop 3,quiet=.true.
          error stop 'D6h mirror mismatch, use iitm-blocks'
       endif
    endif
!$omp parallel do schedule(static) private(j,mirror,sgn,t,m,vq,op,ip,idx,z)
    do i=1,nm
     do j=first,first+cols-1
      do mirror=0,merge(1,0,s==1.or.s==2)
       sgn=1-2*mirror
       t=sgn*azimuth(i); m=sgn*azimuth(j); vq=(t-m)/6
       if(vertical_pairs.and.vq<0)cycle
       idx=offset(t,vq,degree(i))+degree(j)
       if(idx<1)cycle ! v belongs to a different batch
       op=2-pol(i); ip=pol(j)
       z=tile(i,j-first+1)*phase(degree(j))
       if(mirror==1.and.pol(i)/=ip)z=-z
       ! For a bullet j runs through consecutive incident polarization pairs.
       ! Both components are combined by the same thread for each row i.
       ! Write its two contributions in the MSTM incident basis.
       if(size(coeff,2)==1)then
         coeff(op,1,idx)=-z
       else if(both_polarizations.and.ip==1)then
         coeff(op,1,idx)=coeff(op,1,idx)+z
         coeff(op,2,idx)=coeff(op,2,idx)-z
       else
         coeff(op,1,idx)=merge(z,-z,ip==1)
         coeff(op,2,idx)=-z
       endif
      enddo
     enddo
    enddo
!$omp end parallel do
    first=first+cols
   enddo
   close(unit)
  enddo
  deallocate(degree,azimuth,pol,tile)
 enddo
 if(d6h)optics_done=.true.
end subroutine
! Dense columns from a general boundary have no symmetry. Convert the two
! incident polarizations directly into the degree table in bounded tiles.
! Each n owns distinct offsets. Use the same operations as coefficients().
#if defined(IITM_BLAS_SO3) && BEM_SO3_STORAGE_KIND == 8
subroutine read_dense(path,order,vmax,offset,phase,coeff)
 character(*),intent(in)::path
 integer,intent(in)::order,vmax
 integer(8),intent(in)::offset(-order:,-vmax:,:)
 complex(8),intent(in)::phase(:)
 complex(8),intent(out)::coeff(:,:,:)
 complex(8),allocatable::tile(:,:,:,:)
 complex(4),allocatable::single_tile(:,:,:,:)
 complex(8)::a,b
 integer::blk,width,unit,first,cols,n,l,j,m,t,p,tn
 integer(8)::idx,bytes
 blk=order*(order+2)
 if(vmax/=2*order.or.size(coeff,2)/=2.or.size(coeff,3,kind=8)/=int(blk,8)*blk) &
      error stop 'invalid dense degree layout'
 width=min(blk,max(1,33554432/(64*blk)))
 open(newunit=unit,file=path,access='stream',form='unformatted',status='old',action='read')
 inquire(unit=unit,size=bytes)
 if(dense_c64)then
  if(bytes/=32_8*blk*blk)error stop 'incompatible dense FP32 scratch'
  allocate(single_tile(2,blk,2,width))
 else
  if(bytes/=64_8*blk*blk)error stop 'incompatible dense T file'
  allocate(tile(2,blk,2,width))
 endif
 do first=1,blk,width
  cols=min(width,blk-first+1)
  if(dense_c64)then
   read(unit)single_tile(:,:,:,1:cols)
  else
   read(unit)tile(:,:,:,1:cols)
  endif
!$omp parallel do schedule(dynamic) private(j,l,m,t,p,tn,a,b,idx)
  do n=1,order
   do j=1,cols
    l=int(sqrt(dble(first+j-1)))
    m=first+j-1-l*(l+1)
    do t=-n,n
     tn=n*(n+1)+t
     idx=offset(t,t-m,n)+l
     do p=1,2
      if(dense_c64)then
       ! Widen the original FP32 values before any arithmetic.
       a=cmplx(single_tile(p,tn,1,j),kind=8)*phase(l)
       b=cmplx(single_tile(p,tn,2,j),kind=8)*phase(l)
      else
       a=tile(p,tn,1,j)*phase(l)
       b=tile(p,tn,2,j)*phase(l)
      endif
      coeff(p,1,idx)=a-b
      coeff(p,2,idx)=-a-b
     enddo
    enddo
   enddo
  enddo
!$omp end parallel do
 enddo
 close(unit)
 if(allocated(tile))deallocate(tile)
 if(allocated(single_tile))deallocate(single_tile)
end subroutine
#endif
end module
program bem_so3
use bem_mstm_average
#if defined(IITM_BLAS_SO3) && BEM_SO3_STORAGE_KIND == 8
use iitm_block_input, only: read_dense,dense_c64
#endif
use iitm_block_input, only: read_blocks,both_polarizations,vertical_pairs,azimuth_limit, &
     report_path,power,extinction,energy_defect,passivity_defect
implicit none
logical::compact,native,tiled
integer::n,nt,blk,j,cyclic,rows,l,m,qbatch,stat_batch
character(32)::batch_option
integer,allocatable::counts(:)
character(4096)::file,arg,block_folder
complex(BEM_SO3_STORAGE_KIND),allocatable::tc(:,:,:,:)
real(8),allocatable::theta(:),smc(:,:,:),mueller(:,:,:)
call get_command_argument(1,arg)
if(trim(arg)=='--workspace')then
 write(*,'(A,I0)') 'shared_dm_panel ',batch
#ifdef IITM_BLAS_SO3
 write(*,'(A)') 'iitm_blocks 1'
 write(*,'(A)') 'iitm_c6v_pairs 1'
 write(*,'(A)') 'iitm_d6h_pairs 1'
 write(*,'(A)') 'iitm_native_max_order 300'
 write(*,'(A)') 'iitm_d6h_batched 440 8'
 write(*,'(A)') 'iitm_c6v_restricted 440 8'
#endif
 stop
endif
read(arg,*)n
call get_command_argument(2,arg);read(arg,*)nt
blk=n*(n+2)
if(n<1.or.n>440.or.nt<1)error stop 'invalid order/angular count'
call get_command_argument(6,arg);read(arg,*)cyclic
if(cyclic<1)error stop "invalid symmetry order"
call get_command_argument(7,arg);compact=trim(arg)=='compact'
tiled=.false.
#if defined(IITM_BLAS_SO3) && BEM_SO3_STORAGE_KIND == 8
dense_c64=trim(arg)=='dense-tiled-c64'
tiled=trim(arg)=='dense-tiled'.or.dense_c64
if(tiled.and.cyclic/=1)error stop 'dense-tiled requires the full dense T'
#endif
native=.false.
#ifdef IITM_BLAS_SO3
vertical_pairs=trim(arg)=='iitm-c6v-pairs'.or.trim(arg)=='iitm-d6h-pairs'
both_polarizations=trim(arg)=='iitm-c6v-pairs'.or.trim(arg)=='iitm-c6v'
native=trim(arg)=='iitm-blocks'.or.both_polarizations.or.vertical_pairs
#endif
if(command_argument_count()>7.and.trim(arg)=='iitm-d6h-pairs')then
 call get_command_argument(8,report_path)
 if(command_argument_count()>8)then
    call get_command_argument(9,file);read(file,*)azimuth_limit
    if(azimuth_limit<1.or.azimuth_limit>n)error stop 'invalid D6h azimuth limit'
 endif
else if(command_argument_count()>7)then
 if(.not.(vertical_pairs.and.both_polarizations))error stop 'azimuth limit requires native C6v pairs'
 call get_command_argument(8,file);read(file,*)azimuth_limit
 if(azimuth_limit<3.or.azimuth_limit>440)error stop 'invalid azimuth limit'
endif
qbatch=0
if(trim(arg)=='iitm-d6h-pairs')then
 if(n>300)qbatch=8
 call get_environment_variable('IITM_SO3_BATCH',batch_option)
 if(len_trim(batch_option)>0)then
    if(verify(trim(batch_option),'0123456789')/=0)error stop 'invalid IITM_SO3_BATCH'
    read(batch_option,*,iostat=stat_batch)qbatch
    if(stat_batch/=0.or.qbatch<1.or.qbatch>147)error stop 'IITM_SO3_BATCH must be in [1,147]'
 endif
else if(n>300.and.(azimuth_limit==0.or.azimuth_limit>178))then
 error stop 'large analytic order requires paired D6h or restricted C6v'
endif
if(n>256.and..not.native)error stop 'large analytic orders require native IITM blocks'
if(native.and.cyclic/=6)error stop 'native blocks require sixfold rotation'
if(len_trim(arg)>0.and..not.(compact.or.native.or.tiled))error stop 'unknown storage layout'
rows=blk
if(compact)then
 allocate(counts(0:cyclic-1));counts=0
 do l=1,n
  do m=-l,l
   counts(modulo(m,cyclic))=counts(modulo(m,cyclic))+1
  enddo
 enddo
 rows=maxval(counts)
endif
allocate(theta(nt),smc(4,4,0:2*n),mueller(4,4,nt))
call get_command_argument(3,file)
if(native.or.tiled)then
 block_folder=file
else
 allocate(tc(2,rows,2,blk))
open(10,file=trim(file),access='stream',form='unformatted',status='old',action='read')
read(10)tc
close(10)
endif
call get_command_argument(4,file)
open(10,file=trim(file),access='stream',form='unformatted',status='old',action='read')
read(10)theta
close(10)
if(native)then
 call coefficients(n,sm=smc,cyclic_order=cyclic,read_degree=read_blocks,input_path=block_folder,mirror_polarization=.not.both_polarizations,vertical_pairs=vertical_pairs,azimuth_limit=azimuth_limit,azimuth_batch=qbatch)
#if defined(IITM_BLAS_SO3) && BEM_SO3_STORAGE_KIND == 8
else if(tiled)then
 call coefficients(n,sm=smc,cyclic_order=1,read_degree=read_dense,input_path=trim(block_folder))
#endif
else
 call coefficients(n,tc,smc,cyclic,compact)
endif
do j=1,nt
 call ranorienscatmatrixcalc(cos(theta(j)),smc,2*n,mueller(:,:,j))
enddo
call get_command_argument(5,file)
open(10,file=trim(file),access='stream',form='unformatted',status='replace')
write(10)mueller
close(10)
if(len_trim(report_path)>0)then
 open(10,file=trim(report_path),status='replace',action='write')
 write(10,*)power,extinction,energy_defect,passivity_defect
 close(10)
endif
end program
