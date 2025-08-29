docker run -itd -v /home/w00899:/workspace  --shm-size 8G  --name  ubuntu_c_go_java_python_ctner ubuntu_c_go_java_python:v1 
docker exec -it 5baa45fb267c  bash        ~~~ 154


apt-get update
apt-get install sudo
sudo apt-get install build-essential cmake

sudo apt-get install git
git clone https://github.com/clab/dynet.git


gcc -fPIC -I/workspace/dynet_workbench/dynet -c LinSeer_TS_Gauss.cpp -g -o LinSeer_TS_Gauss.o
gcc -shared -o libLinSeer_TS_Gauss.so LinSeer_TS_Gauss.o
gcc -fPIC -c linseer_main.c -g -o linseer_main.o
gcc -o linseer_main linseer_main.o -L. -lLinSeer_TS_Gauss -Wl,-rpath,. -ldynet





gcc -fPIC -c LinSeer_TS_Gauss.cpp -g -o LinSeer_TS_Gauss.o 
gcc -shared -o libLinSeer_TS_Gauss.so LinSeer_TS_Gauss.o
gcc -fPIC -c linseer_main.c -g -o linseer_main.o 
gcc -o linseer_main linseer_main.o -L. -lLinSeer_TS_Gauss -lstdc++  -Wl,-rpath,. 

#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/workspace/dynet_workbench/dynet/examples/dlinear_mod
./linseer_main


~~~~~~~~~~~~~   编译arm lib

arm-linux-gnueabihf-g++ -fPIC -c LinSeer_TS_Gauss.cpp -g -o LinSeer_TS_Gauss.o
arm-linux-gnueabihf-g++ -shared -o libLinSeer_TS_Gauss.so LinSeer_TS_Gauss.o




valgrind --leak-check=full ./linseer_main

你可以在链接阶段使用 -Wl,-rpath 标志来嵌入库路径到可执行文件中。例如：
g++ -o linseer_main linseer_main.o -L. -lLinSeer_TS_Gauss -Wl,-rpath,. -ldynet


gcc -fPIC -I/workspace/dynet_workbench/eigen  -c linseer_eigen.cpp -g -o linseer_eigen.o
gcc -o linseer_eigen linseer_eigen.o -lstdc++



Windows 平台下的编译
在 Windows 平台上，你可以使用 g++ 和 MinGW 来编译和链接动态库。

要在 Windows 平台上生成 DLL，可以使用以下命令行指令：
g++ -DBUILDING_DLL -shared -o example.dll example.cpp


要在 Linux 平台上生成 SO，可以使用以下命令行指令：
g++ -fPIC -shared -o libexample.so example.cpp





gcc -g -o linseer_main linseer_main.o -L. -lLinSeer_TS_Gauss -Wl,-rpath,. -ldynet


以下是一个示例GDB会话，说明如何检查核心转储文件：

启动GDB并加载核心转储文件：

gdb ./my_program core.385640

​
查看崩溃位置：

(gdb) bt

​
假设你的输出看起来像这样：

#0  0x00000000004015c7 in main () at my_program.cpp:26

​
这表明程序在 my_program.cpp 文件的第 26 行崩溃。

列出崩溃位置的代码：

(gdb) list 21,31

​
你将看到第 21 行到第 31 行的代码，重点关注第 26 行。

查看变量值：

假设第 26 行涉及变量 ptr，你可以查看其值：

(gdb) frame 0
(gdb) print ptr



gcc -fPIC -c para_load.cpp -g -o para_load.o
gcc -o para_load para_load.o  -lstdc++