import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, copy
import pandas as pd
import dynet as dy

def dynet_load_from_torch(dynet_parameters_list, torch_state_dict):
    for p_dynet, p_torch in zip(dynet_parameters_list, torch_state_dict.values()):
        p_dynet.set_value(p_torch)


def MAE(pred, true):
    pred_np = np.array(pred)
    true_np = np.array(true)
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    pred_np = np.array(pred)
    true_np = np.array(true)
    return np.mean((pred_np - true_np) ** 2)


def moving_average(window, data, pred_length):
   sigma = np.std(data[-window:])
   yhat = []
   data = data.copy()
   for i in range(0,pred_length):
       next = np.mean(data[-window:])
       data.append(next)
       yhat.append(next)
   
   y_upper = [i+3*sigma for i in yhat]
   y_lower = [i-3*sigma for i in yhat]
    
   return yhat,y_upper, y_lower


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class Dlinear_mod_Dynet:
    """
    dynet model define
    """
    def series_decomp(self, x, kernel_size=25, stride=1):
        # Padding on the both ends of time series
        pad_length = (kernel_size - 1) // 2
        x_padded = np.pad(x, pad_length, mode='edge')

        # Calculate moving average
        averages = [np.mean(x_padded[i:i+kernel_size]) for i in range(0,len(x_padded)-kernel_size+1, stride)]
        
        moving_mean = np.array(averages)
        
        
        # pad the moving_mean to  match the length of original x
        pad_width = (len(x)-len(moving_mean)) // 2
        moving_mean_padded = np.pad(moving_mean, pad_width, mode='edge')
        
        res = x - moving_mean_padded
        
        return res, moving_mean_padded     
    
    def __init__(self,seq_len,pred_len,kernel_size,enc_in,finetune) -> None:
        self.m = dy.Model()
        
        self.Linear_Seasonal_W = self.m.add_parameters((pred_len, seq_len))
        self.Linear_Seasonal_b = self.m.add_parameters(pred_len)
        self.Linear_Trend_W = self.m.add_parameters((pred_len, seq_len))
        self.Linear_Trend_b = self.m.add_parameters(pred_len)

        self.online_layer_Seasonal_W = self.m.add_parameters((pred_len, pred_len))
        self.online_layer_Seasonal_b = self.m.add_parameters(pred_len)
        self.online_layer_Trend_W = self.m.add_parameters((pred_len, pred_len))
        self.online_layer_Trend_b = self.m.add_parameters(pred_len)


    def __call__(self, input):
        #input_season,input_trend = self.series_decomp(input.npvalue())
        input_season,input_trend = self.series_decomp(input)
        season_dy = dy.inputTensor(input_season)
        trend_dy = dy.inputTensor(input_trend)
       
        #seasonal_output = self.Linear_Seasonal_W * season_dy + self.Linear_Seasonal_b
        seasonal_output = dy.affine_transform([self.Linear_Seasonal_b, self.Linear_Seasonal_W, season_dy])
        #trend_output = self.Linear_Trend_W * trend_dy + self.Linear_Trend_b
        trend_output = dy.affine_transform([self.Linear_Trend_b, self.Linear_Trend_W, trend_dy])
        
        #seasonal_output = self.online_layer_Seasonal_W * seasonal_output + self.online_layer_Seasonal_b
        seasonal_output = dy.affine_transform([self.online_layer_Seasonal_b, self.online_layer_Seasonal_W, seasonal_output])
        #trend_output = self.online_layer_Trend_W * trend_output + self.online_layer_Trend_b
        trend_output = dy.affine_transform([self.online_layer_Trend_b, self.online_layer_Trend_W, trend_output])
        
        y_pred = seasonal_output.npvalue() + trend_output.npvalue()
        return y_pred



class DLinear_mod(nn.Module):
    """
    Decomposition-Linear
    """
    #def __init__(self, configs, device):
    def __init__(self, seq_len, pred_len, kernel_size, enc_in, finetune, device):
        super(DLinear_mod, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Decompsition Kernel Size
        #kernel_size = configs.kernel_size
        self.decompsition = series_decomp(kernel_size)
        self.individual = False
        self.channels = enc_in
        self.finetune = finetune

        if self.individual:
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            
            for i in range(self.channels):
                self.Linear_Seasonal.append(nn.Linear(self.seq_len,self.pred_len))
                self.Linear_Trend.append(nn.Linear(self.seq_len,self.pred_len))

                # Use this two lines if you want to visualize the weights
                # self.Linear_Seasonal[i].weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
                # self.Linear_Trend[i].weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len,self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len,self.pred_len)
            self.online_layer_Seasonal = nn.Linear(self.pred_len, self.pred_len)
            self.online_layer_Trend = nn.Linear(self.pred_len, self.pred_len)
            
            # Use this two lines if you want to visualize the weights
            # self.Linear_Seasonal.weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
            # self.Linear_Trend.weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))

        
        nn.init.eye_(self.online_layer_Seasonal.weight)
        nn.init.zeros_(self.online_layer_Seasonal.bias)
        nn.init.eye_(self.online_layer_Trend.weight)
        nn.init.zeros_(self.online_layer_Trend.bias)  
        
        if finetune:
            for name, param in self.named_parameters():
                param.requires_grad = False
            
            for name, param in self.online_layer_Seasonal.named_parameters():
                param.requires_grad = True
                
            for name, param in self.online_layer_Trend.named_parameters():
                param.requires_grad = True                
                               
        else:
            for name, param in self.online_layer_Seasonal.named_parameters():
                param.requires_grad = False

            for name, param in self.online_layer_Trend.named_parameters():
                param.requires_grad = False


    def forward(self, x):
        # x: [Batch, Input length, Channel]
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init, trend_init = seasonal_init.permute(0,2,1), trend_init.permute(0,2,1)
        if self.individual:
            seasonal_output = torch.zeros([seasonal_init.size(0),seasonal_init.size(1),self.pred_len],dtype=seasonal_init.dtype).to(seasonal_init.device)
            trend_output = torch.zeros([trend_init.size(0),trend_init.size(1),self.pred_len],dtype=trend_init.dtype).to(trend_init.device)
            for i in range(self.channels):
                seasonal_output[:,i,:] = self.Linear_Seasonal[i](seasonal_init[:,i,:])
                trend_output[:,i,:] = self.Linear_Trend[i](trend_init[:,i,:])
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)
            
            seasonal_output = self.online_layer_Seasonal(seasonal_output)
            trend_output = self.online_layer_Trend(trend_output)

        x = seasonal_output + trend_output

        return x.permute(0,2,1) # to [Batch, Output length, Channel]
        
model_his_len = 720
model_pred_len = 72
device = torch.device('cpu')
DLinear_model_num = 8

dy.renew_cg()

'''
def write_to_file_with_limit(file, list_from_array, max_length=1024):
    current_line_length = 0
    
    for sub_list in list_from_array:
        for item in sub_list:
            item_str = str(item) + ' '
            item_length = len(item_str)
            
            # Check if adding the next item would exceed the max_length
            if current_line_length + item_length > max_length:
                file.write('\n')  # Start a new line
                current_line_length = 0
            
            file.write(item_str)
            current_line_length += item_length
            
    file.write('\n')  # Ensure ending with a new line
    
    
#write_to_file_with_limit(file, list_from_array)    
'''

for i in range(1,DLinear_model_num+1):
    src_setting = './DLinear_mod_Standard_Class{}_{}_{}/checkpoint.pth'.format(i,model_his_len,model_pred_len)

    # %% 1. torch load from torch model
    Dlinear_model = DLinear_mod(model_his_len,model_pred_len,25, 1, 0, device)
    Dlinear_model.to(device)
    Dlinear_model.load_state_dict(torch.load(src_setting,map_location=torch.device('cpu')))
    Dlinear_model.eval()
    
    print("Load Pytorch model", src_setting)

    state_dict = Dlinear_model.state_dict()
    
    for name, param in state_dict.items():
        print(f"Parameter name: {name}")
        print(f"Parameter size: {param.size()}")
        print(f"Parameter values: {param}")
        print("-" * 40)
    
    # %% 2. dynet load from torch model
    Dlinear_model_Dynet = Dlinear_mod_Dynet( model_his_len,model_pred_len,25, 1, 0 )

    dynet_load_from_torch(Dlinear_model_Dynet.m.parameters_list(),
                          Dlinear_model.state_dict())

    
    for param in Dlinear_model_Dynet.m.parameters_list():
        print(f"Parameter name: {param.name()}")
        print(f"Parameter value: {param.value()}")
        #print(f"Parameter value numpy: {param.value().npvalue()}")
        print("-" * 40)
    
    print("Load Dynet model and copy parameters from Pytorch model")
    
    # %% 3. save to dynet model file
    dst_setting = './DLinear_mod_Standard_Class{}_{}_{}/checkpoint.model'.format(i,model_his_len,model_pred_len)
    Dlinear_model_Dynet.m.save(dst_setting)
    print("Save Dynet model", dst_setting)

    # %% 4. save to dynet-c model file
    dst_setting_c = './DLinear_mod_Standard_Class{}_{}_{}/checkpoint-c.model'.format(i,model_his_len,model_pred_len)
    print("Save Dynet-c model", dst_setting_c)
    with open(dst_setting_c, 'w') as file:
        file.write('#Parameter# /_0 {72,720} 829441 ZERO_GRAD\n')  
        np_array = np.array(Dlinear_model.Linear_Seasonal.weight.tolist())
        transposed_array = np_array.T
        list_from_array = transposed_array.tolist()
        for sub_list in list_from_array:
            for item in sub_list:
                file.write(str(item) + ' ')
        file.write('\n')            

        file.write('#Parameter# /_1 {72} 1153 ZERO_GRAD\n')  
        for item in Dlinear_model.Linear_Seasonal.bias.tolist():
            file.write(str(item) + ' ')
        file.write('\n')            

        file.write('#Parameter# /_2 {72,720} 829441 ZERO_GRAD\n')  
        np_array = np.array(Dlinear_model.Linear_Trend.weight.tolist())
        transposed_array = np_array.T
        list_from_array = transposed_array.tolist()
        for sub_list in list_from_array:
            for item in sub_list:
                file.write(str(item) + ' ')
        file.write('\n')            

        file.write('#Parameter# /_3 {72} 1153 ZERO_GRAD\n')  
        for item in Dlinear_model.Linear_Trend.bias.tolist():
            file.write(str(item) + ' ')
        file.write('\n')    


        file.write('#Parameter# /_4 {72,72} 82945 ZERO_GRAD\n')  
        np_array = np.array(Dlinear_model.online_layer_Seasonal.weight.tolist())
        transposed_array = np_array.T
        list_from_array = transposed_array.tolist()
        for sub_list in list_from_array:
            for item in sub_list:
                file.write(str(item) + ' ')
        file.write('\n')            

        file.write('#Parameter# /_5 {72} 1153 ZERO_GRAD\n')  
        for item in Dlinear_model.online_layer_Seasonal.bias.tolist():
            file.write(str(item) + ' ')
        file.write('\n')            

        file.write('#Parameter# /_6 {72,72} 82945 ZERO_GRAD\n')  
        np_array = np.array(Dlinear_model.online_layer_Trend.weight.tolist())
        transposed_array = np_array.T
        list_from_array = transposed_array.tolist()
        for sub_list in list_from_array:
             for item in sub_list:
                file.write(str(item) + ' ')
        file.write('\n')            

        file.write('#Parameter# /_7 {72} 1153 ZERO_GRAD\n')  
        for item in Dlinear_model.online_layer_Trend.bias.tolist():
            file.write(str(item) + ' ')
        file.write('\n')              
