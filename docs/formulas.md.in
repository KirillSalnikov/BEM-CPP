---
title: "BEM-CPP 2.0. Формулы и реализация"
lang: ru
---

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

@code scripts/mesh.py | def load_mesh(
@code surface/geometry.hpp | struct Mesh {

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

@code facets/operator.hpp | inline void kernel(
@code facets/operator.hpp | inline void put(
@code facets/solve.cpp | void incoming(

## Квадратура и симметрия

Для узлового представления $\mathbf J(\mathbf y)\simeq\sum_i l_i(\mathbf y)\mathbf J_i$
вес ближней пары содержит интеграл $\int_f G(\mathbf x,\mathbf y)l_i(\mathbf y)dS_y$.
На треугольнике используются либо полиномы до второй степени, либо сетка переменного порядка.
Сгущение вблизи проекции точки наблюдения интегрирует особенности внутри грани.
Грани остаются плоскими.

@code facets/operator.hpp | inline void corrected(
@code facets/device.cu | void fan_integral(
@code facets/patches.hpp | void near_weights(
@code facets/device.cu | void horizontal(
@code surface/weights.hpp | struct Near {
@code surface/product.cu | ProductInfo device_product(

У призмы $D_{6h}$ используются проекторы вращений
$P_s=\sum_{g=0}^5 e^{-2\pi i sg/6}R_g/6$ и две чётности по высоте. После перехода
к локальным базисам секторы $s$ и $6-s$ связаны отражением. Остаются восемь файлов
и двенадцать независимых факторизаций. Для общей формы решается единая плотная система.

@code surface/assembly.hpp | inline void assemble_sector(
@code surface/probes.hpp | void excite(
@code surface/solver.hpp | inline void solve(
@code facets/solve.cpp | void compute(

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

@code scripts/facets.py | def _device_arrays(
@code facets/solve.cpp | PanelTimes panel_solve(
@code surface/cuda.hpp | void contract_panel(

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

@code facets/directions.hpp | inline void accumulate(
@code facets/directions.hpp | void radiation(
@code surface/radiation.cu | __global__ void detect(
@code scripts/project.py | def response(
@code scripts/project.py | def evaluate_many(
@code scripts/project.py | def fourier(
@code surface/far.cpp | void evaluate(
@code scripts/direct_so3.py | def mueller(

При одновременном повороте тела, пучка и плоскости рассеяния компоненты $F$ в сопутствующих базисах сохраняются. После зеркального отражения восстанавливаем правую тройку сменой знака перпендикулярной оси. Если дополнительно увеличить все физические длины и длину волны в $s$ раз при постоянных $ka$ и $m$, то

$$
F'=s D F D,\qquad
\langle M'\rangle=s^2 S \langle M\rangle S,\qquad
D=\operatorname{diag}(1,-1),\quad S=\operatorname{diag}(1,1,-1,-1).
$$

Здесь скобки обозначают равномерное усреднение по ориентациям. У зеркальной пары $M_{14}$ меняет знак. Для одной хиральной формы он может сохраняться после усреднения. В тесте заново читается преобразованная граница OBJ, выполняется одно решение для фиксированного падения и одно через T для каждой из двух дискретизаций треугольника.

@code tests/test_facets.py | def test_oblique_basis_and_mirror_parity(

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

@code scripts/bem_cli.py | def default_euler(
@code facets/directions.hpp | inline void accumulate(

Для разложения до $L$ степени полиномов усреднённой матрицы в $\cos\theta$ не превосходят $2L$.
Сохранённые в `angular.bin` значения на узлах Чебышёва дают эти полиномы при любом угле.
Вариант Гаусса использует конечную спектральную свёртку. Для общего тела амплитуды
усредняются через коэффициенты связи в модифицированной реализации MSTM.

@code scripts/direct.py | def fold_d6h(
@code surface/angular.cpp | void integrate(
@code vendor/iitm/mstm/so3_average.f90 | subroutine coefficients(
@code scripts/quadrature.py | def interpolate(
@code scripts/bem_cli.py | def resample(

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

@code surface/residual.hpp | struct Residual {
@code facets/solve.cpp | Verification residual(
@code facets/solve.cpp | double incoming_device(
@code facets/device.cu | __global__ void regular_columns(
@code scripts/ensemble.py | def iter_results(
@code scripts/bem_cli.py | def per_shape_change(
@code scripts/bem_cli.py | def compare(
@code scripts/sphere.py | def mie(
