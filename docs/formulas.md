# BEM-CPP 2.0. Формулы и реализация

<!-- Generated from docs/formulas.md.in by scripts/build_formula_map.py -->

## Положение тела и масштаб

При $e^{-i\omega t}$ пассивный материал имеет показатель $m=n+i\kappa$ с $\kappa\geq 0$.
Внешнее волновое число $k_0=2\pi/\lambda$. Программа хранит координаты $k_0(\mathbf x-\mathbf c)$,
где $\mathbf c$ — объёмный центр. Для ориентированной границы

$$
V=\frac16\sum_f \mathbf a_f\cdot(\mathbf b_f\times\mathbf c_f),\qquad
a=\sqrt[3]{3V/(4\pi)},\qquad ka=k_0a .
$$

При чтении файла его геометрия масштабируется по заданному $ka$. У правильной призмы с расстоянием
между параллельными гранями $W$ и высотой $H$ имеем $V=\sqrt3 W^2H/2$ и $A=H/W$.

- [`load_mesh`](../scripts/mesh.py#L358) · `scripts/mesh.py`, строка 358
- [`Mesh`](../surface/geometry.hpp#L177) · `surface/geometry.hpp`, строка 177

## Два тока на границе

Пусть $\mathbf h=Z_0\mathbf H$, $N\mathbf v=\mathbf n\times\mathbf v$ для внешней нормали.
На открытой грани неизвестны четыре касательные компоненты токов $\mathbf J=N\mathbf h$ и $\mathbf M=-N\mathbf E$.
В безразмерных координатах

$$
S_t\mathbf u=\int_\Gamma\frac{e^{it\rho}}{4\pi\rho}\mathbf u(\mathbf y)\,dS_y,\quad
K_t=\mathrm{p.v.}\,N\nabla\times S_t,\quad
D_t=(t^2 I+\nabla\nabla\cdot)S_t .
$$

Введём $\epsilon=m^2$, $\Delta D=D_1-D_m$. Сложение предельных уравнений даёт

$$
\begin{pmatrix} I-K_1+K_m&-iN\Delta D\\
iN\Delta D & (1+\epsilon)I/2-K_1+\epsilon K_m\end{pmatrix}
\binom{\mathbf J}{\mathbf M}=\binom{N\mathbf h_0}{-N\mathbf E_0}.
$$

Скачки слоёв записаны явно на диагонали. В разности гессианов сокращаются ведущие члены.
При $|m|\rho\ll1$ выражения с близкими значениями экспонент вычисляются рядами.

- [`kernel`](../facets/operator.hpp#L114) · `facets/operator.hpp`, строка 114
- [`put`](../facets/operator.hpp#L192) · `facets/operator.hpp`, строка 192
- [`incoming`](../facets/solve.cpp#L98) · `facets/solve.cpp`, строка 98

## Квадратура и симметрия

Для узлового представления $\mathbf J(\mathbf y)\simeq\sum_i l_i(\mathbf y)\mathbf J_i$
вес ближней пары содержит интеграл $\int_f G(\mathbf x,\mathbf y)l_i(\mathbf y)dS_y$.
На треугольнике используются либо полиномы до второй степени, либо сетка переменного порядка.
Сгущение вблизи проекции точки наблюдения интегрирует особенности внутри грани.
Грани остаются плоскими.

- [`corrected`](../facets/operator.hpp#L149) · `facets/operator.hpp`, строка 149
- [`fan_integral`](../facets/device.cu#L439) · `facets/device.cu`, строка 439
- [`near_weights`](../facets/patches.hpp#L76) · `facets/patches.hpp`, строка 76
- [`horizontal`](../facets/device.cu#L115) · `facets/device.cu`, строка 115
- [`Near`](../surface/weights.hpp#L275) · `surface/weights.hpp`, строка 275
- [`device_product`](../surface/product.cu#L351) · `surface/product.cu`, строка 351

У призмы $D_{6h}$ используются проекторы вращений
$P_s=\sum_{g=0}^5 e^{-2\pi i sg/6}R_g/6$ и две чётности по высоте. После перехода
к локальным базисам секторы $s$ и $6-s$ связаны отражением. Остаются восемь файлов
и двенадцать независимых факторизаций. Для общей формы решается единая плотная система.

- [`assemble_sector`](../surface/assembly.hpp#L80) · `surface/assembly.hpp`, строка 80
- [`excite`](../surface/probes.hpp#L51) · `surface/probes.hpp`, строка 51
- [`solve`](../surface/solver.hpp#L25) · `surface/solver.hpp`, строка 25
- [`compute`](../facets/solve.cpp#L326) · `facets/solve.cpp`, строка 326

На треугольной сетке ключ `--gpu-tile` разбивает множество мод на группы
$I,J$ шириной не более $w$. Для каждой группы входов решаем $A X_J=B_J$,
затем вычисляем $T_{IJ}=P_I X_J$ по всем группам выходов, в том числе при $I\ne J$.
При $n$ строках системы и $q=2L(L+2)$ модах основные массивы требуют
$n^2+(2n+q)w$ комплексных элементов GPU. Дополнительно нужны таблицы волн
и рабочая память библиотек. Полная матрица $q\times q$ собирается в ОЗУ.

При заданном `--gpu-arrays-gib` выбирается полная схема, если для неё
достаточно памяти. Иначе для каждой формы подбирается ширина $w$ из ряда
$2048,1024,512,\ldots,1$. Учитываются пик сборки и размер массивов волн.
Резерв библиотек CUDA и драйвера нужно оставить сверх выбранного бюджета.

- [`_device_arrays`](../scripts/facets.py#L311) · `scripts/facets.py`, строка 311
- [`panel_solve`](../facets/solve.cpp#L206) · `facets/solve.cpp`, строка 206
- [`contract_panel`](../surface/cuda.hpp#L432) · `surface/cuda.hpp`, строка 432

## Ускоренная факторизация для общей формы

В режиме `--tensor-lu` общий оператор и решение хранятся в комплексном FP32.
Диагональные блоки факторизуются без перестановок. Важнейшая операция
при исключении блока и при подстановке имеет вид $C\gets C-AB$.
Для каждой вещественной и мнимой части $x$ с $s=256$ образуются
$h=\mathrm{FP16}(sx)$ и $\ell=\mathrm{FP16}(sx-h)$.
В одном произведении с накоплением FP32 вычисляется приближение

$$
AB\simeq s^{-2}
\begin{bmatrix} A_\ell&A_h&A_h\end{bmatrix}
\begin{bmatrix} B_h\\B_\ell\\B_h\end{bmatrix}.
$$

Комплексный множитель слева разворачивается в пары строк
$\left(\begin{smallmatrix}a&-b\\ b&a\end{smallmatrix}\right)$.
Отброшено произведение двух остатков. Ошибка решения зависит также от
обусловленности и роста элементов при исключении. При нулевом ведущем
элементе, выходе за диапазон или невязке выше $5\cdot10^{-5}$ программа
собирает систему заново и повторяет решение с выбором ведущего элемента.
Невязка на выбранных строках не ограничивает ошибку физических величин.

- [`compensated_update`](../facets/fast_update.cu#L47) · `facets/fast_update.cu`, строка 47
- [`decompose`](../facets/tensor_lu.hpp#L22) · `facets/tensor_lu.hpp`, строка 22
- [`substitute`](../facets/tensor_lu.hpp#L64) · `facets/tensor_lu.hpp`, строка 64

## Поточное исключение по блокам строк

При `--stream-lu` на устройстве хранится одна полоса $[A_{i,:}\mid B_i]$.
Для каждой уже обработанной строки $k<i$ из правой части этой полосы
вычитается $A'_{ik}[U_{k,k+1:}\mid Y_k]$. Остаток нормируется решением

$$
[U_{i,i+1:}\mid Y_i]=(A'_{ii})^{-1}[A'_{i,i+1:}\mid B'_i].
$$

В ОЗУ сохраняются $U$ без единичной диагонали и $Y$.
При обратном ходе $X_i=Y_i-\sum_{j>i}U_{ij}X_j$, а $T=\sum_iP_iX_i$.
Для размеров блоков $w_i$, $n=\sum_i w_i$ и $q$ падающих мод хранилище
на CPU занимает $8[(n^2-\sum_i w_i^2)/2+nq]$ байт в комплексном FP32.
Выбор ведущего элемента в резервной схеме ограничен диагональным блоком.

- [`_stream_arrays`](../scripts/facets.py#L357) · `scripts/facets.py`, строка 357
- [`stream_project`](../facets/stream_lu.hpp#L32) · `facets/stream_lu.hpp`, строка 32
- [`test_streamed_matches_resident_lu`](../tests/test_gpu.py#L362) · `tests/test_gpu.py`, строка 362

## Одна плоская волна без плотной матрицы

Для `--krylov` хранится список близких треугольников для каждого узла.
Дальняя часть применяет узловую квадратуру ко всем остальным источникам.
Ближняя часть применяет сохранённые интегралы с поправками. Скачок на
диагонали равен $D=\operatorname{diag}(1,1,d,d)$, $d=(1+m^2)/2$ в каждом узле.
Глобальный GMRES с перезапусками одновременно уменьшает
$\|D^{-1}(B-AX)\|_F$ для двух поляризаций. Невязка на выходе дополнительно
проверяется на CPU для исходной системы без предобусловливания.

- [`memory`](../scripts/krylov.py#L32) · `scripts/krylov.py`, строка 32
- [`distant_field`](../facets/krylov.cuh#L72) · `facets/krylov.cuh`, строка 72
- [`corrected_field`](../facets/krylov.cuh#L128) · `facets/krylov.cuh`, строка 128
- [`krylov_solve`](../facets/krylov.cuh#L384) · `facets/krylov.cuh`, строка 384
- [`test_matrix_free_two_polarizations`](../tests/test_gpu.py#L406) · `tests/test_gpu.py`, строка 406

## От токов к наблюдаемым величинам

Для матрицы падающих волн $B$, плотной системы $A$ и проектора излучения $P$
сначала решается $AX=B$, затем получается $T=PX$. Для полной нормированной T-матрицы

$$
C_{\mathrm{sca}}=\frac{\lambda^2}{2\pi}\|T\|_F^2,\qquad
C_{\mathrm{ext}}=-\frac{\lambda^2}{2\pi}\operatorname{Re}\operatorname{tr} T .
$$

Величины в мкм² учитывают кратности эквивалентных секторов.
Для одной падающей волны матрица амплитуд $F$ имеет размер $2\times2$ и единицы мкм.
Порядок компонент Стокса — $I,Q,U,V$. При $V=-2\operatorname{Im}(E_\parallel\overline E_\perp)$

$$
M_{ij}=\tfrac12\operatorname{tr}(\sigma_i F\sigma_j F^\dagger),
\qquad (\sigma_0,\sigma_1,\sigma_2,\sigma_3)=(I,\sigma_z,\sigma_x,\sigma_y).
$$

- [`accumulate`](../facets/directions.hpp#L59) · `facets/directions.hpp`, строка 59
- [`radiation`](../facets/directions.hpp#L86) · `facets/directions.hpp`, строка 86
- [`detect`](../surface/radiation.cu#L26) · `surface/radiation.cu`, строка 26
- [`response`](../scripts/project.py#L92) · `scripts/project.py`, строка 92
- [`evaluate_many`](../scripts/project.py#L181) · `scripts/project.py`, строка 181
- [`fourier`](../scripts/project.py#L134) · `scripts/project.py`, строка 134
- [`evaluate`](../surface/far.cpp#L12) · `surface/far.cpp`, строка 12
- [`mueller`](../scripts/direct_so3.py#L65) · `scripts/direct_so3.py`, строка 65

При одновременном повороте тела, пучка и плоскости рассеяния компоненты $F$ в сопутствующих базисах сохраняются. После зеркального отражения восстанавливаем правую тройку сменой знака перпендикулярной оси. Если дополнительно увеличить все физические длины и длину волны в $s$ раз при постоянных $ka$ и $m$, то

$$
F'=s D F D,\qquad
\langle M'\rangle=s^2 S \langle M\rangle S,\qquad
D=\operatorname{diag}(1,-1),\quad S=\operatorname{diag}(1,1,-1,-1).
$$

Здесь скобки обозначают равномерное усреднение по ориентациям. У зеркальной пары $M_{14}$ меняет знак. Для одной хиральной формы он может сохраняться после усреднения. В тесте заново читается преобразованная граница OBJ, выполняется одно решение для фиксированного падения и одно через T для каждой из двух дискретизаций треугольника.

- [`test_oblique_basis_and_mirror_parity`](../tests/test_facets.py#L109) · `tests/test_facets.py`, строка 109

Для фиксированного падения направление наблюдения и две касательные оси вращаются как единая тройка. В представлении степени $\ell$ поворот вокруг фиксированной оси имеет собственные множители $e^{i m\theta}$ с $|m|\le\ell$. Поэтому для T до порядка $L$ достаточно $2L+1$ узлов **полной окружности** для восстановления комплексных амплитуд. Произведения амплитуд ограничены частотой $2L$. Для взвешенного среднего по отдельным положениям достаточно $4L+1$ узлов для вещественных матричных элементов. Точность восстановления относится к уже усечённой T. Прямая проверка реализована в режиме `project --direct-angles`.

## Ориентации

Среднее на группе вращений берётся с мерой
$d\alpha\,d(\cos\beta)\,d\gamma/(8\pi^2)$ при $-1\le\cos\beta\le1$.
При прямой квадратуре две поляризации решаются один раз на направление.
Для поворота плоскости рассеяния переиспользуются линейные комбинации токов.
В $D_{6h}$ дополнительное отражение по высоте требует чётного числа положений вокруг луча.

Если нужны только направления $0^\circ$ и $180^\circ$, поворот $\psi$ не меняет
вектор наблюдения. В Jones-матрице поворачиваются два линейных базиса. Поэтому
амплитуды содержат частоты $0,\pm2$, а их попарные произведения в матрице Мюллера
содержат только $0,\pm2,\pm4$. Ни одна из ненулевых частот не делится на три.
Равновесная сумма при $\psi=0,120^\circ,240^\circ$ оставляет ровно нулевую частоту.
Для $D_{6h}$ используем шесть узлов для совместимости с отражениями.
Эта квадратура точна по $\psi$. Остальные два угла падения требуют уточнения.

- [`default_euler`](../scripts/bem_cli.py#L569) · `scripts/bem_cli.py`, строка 569
- [`accumulate`](../facets/directions.hpp#L59) · `facets/directions.hpp`, строка 59

Для разложения до $L$ степени полиномов усреднённой матрицы в $\cos\theta$ не превосходят $2L$.
Сохранённые в `angular.bin` значения на узлах Чебышёва дают эти полиномы при любом угле.
Вариант Гаусса использует конечную спектральную свёртку. Для общего тела амплитуды
усредняются через коэффициенты связи в модифицированной реализации MSTM.

- [`fold_d6h`](../scripts/direct.py#L24) · `scripts/direct.py`, строка 24
- [`integrate`](../surface/angular.cpp#L307) · `surface/angular.cpp`, строка 307
- [`coefficients`](../vendor/iitm/mstm/so3_average.f90#L24) · `vendor/iitm/mstm/so3_average.f90`, строка 24
- [`interpolate`](../scripts/quadrature.py#L9) · `scripts/quadrature.py`, строка 9
- [`resample`](../scripts/bem_cli.py#L1136) · `scripts/bem_cli.py`, строка 1136

## Проверка точности

Абсолютная разница каждого элемента нормируется на $M_{11}$ второго расчёта при том же угле.
Величина $\delta=100\max_{ij,\theta}|M_{ij}-M^{\mathrm{ref}}_{ij}|/M^{\mathrm{ref}}_{11}$ дана в процентах.
Линейная деполяризация назад определяется из средних значений
$\mathrm{LDR}=(M_{11}-M_{22})/(M_{11}+M_{22})$ при $180^\circ$.

Для ансамбля частиц с одинаковыми весами обозначим через $C^p$ и $F^p$ матрицы одной формы на первой и второй сетке, уже усреднённые по ориентациям. Тогда в режиме `compare --per-shape`

$$
\delta_{\mathrm{shapes}}=100\max_{ij,\theta}
\frac{\sum_p |C^p_{ij}(\theta)-F^p_{ij}(\theta)|}
{\sum_p F^p_{11}(\theta)}.
$$

Все слагаемые относятся к одному углу и одному элементу. По неравенству треугольника разность уже усреднённых матриц в этой нормировке не превышает $\delta_{\mathrm{shapes}}$. Это проверка двух последовательных расчётов. Систематическая ошибка, общая для обеих сеток, может остаться незамеченной.

Невязка решённой линейной системы и изменение при сгущении сетки оценивают разные источники ошибок.
Общий решатель в режиме `--check all` повторно собирает в FP64 все строки и правые части.
В $D_{6h}$ оцениваются две фазовые комбинации правых частей каждого блока.
Число узлов относится к представителям орбит.

- [`Residual`](../surface/residual.hpp#L73) · `surface/residual.hpp`, строка 73
- [`residual`](../facets/solve.cpp#L282) · `facets/solve.cpp`, строка 282
- [`incoming_device`](../facets/solve.cpp#L177) · `facets/solve.cpp`, строка 177
- [`regular_columns`](../facets/device.cu#L589) · `facets/device.cu`, строка 589
- [`iter_results`](../scripts/ensemble.py#L99) · `scripts/ensemble.py`, строка 99
- [`per_shape_change`](../scripts/bem_cli.py#L1205) · `scripts/bem_cli.py`, строка 1205
- [`compare`](../scripts/bem_cli.py#L1254) · `scripts/bem_cli.py`, строка 1254
- [`mie`](../scripts/sphere.py#L9) · `scripts/sphere.py`, строка 9
