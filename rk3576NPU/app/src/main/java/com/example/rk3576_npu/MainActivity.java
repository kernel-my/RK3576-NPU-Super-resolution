package com.example.rk3576_npu;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;

import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.res.AssetManager;
import android.hardware.usb.UsbDevice;
import android.hardware.usb.UsbDeviceConnection;
import android.hardware.usb.UsbManager;
import android.os.Bundle;
import android.util.Log;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import com.example.rk3576_npu.databinding.ActivityMainBinding;

import java.util.HashMap;

public class MainActivity extends AppCompatActivity {

    // Used to load the 'native-lib' library on application startup.
    static {
        System.loadLibrary("native-lib");
    }

    private static final String TAG = "xulong";

    private ActivityMainBinding binding;

    private static final int VENDOR_ID = 0x0bda;  // 替换成你的摄像头的 Vendor ID
    private static final int PRODUCT_ID = 0x3036; // 替换成你的摄像头的 Product ID


    private UsbManager mUsbManager;
    private UsbDevice mUsbDevice;
    private UsbDeviceConnection mConnection;

    private SurfaceView mSurfaceView;
    private Button mStartButton;
    private Button mStopButton;
    private TextView mStatusText;

    // --- JNI 接口 ---
    public native void startCameraStream(AssetManager assetManager, int fileDescriptor, int vid, int pid);
    public native void stopCameraStream();
    public native void setSurface(Surface surface);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        // 使用 View Binding 初始化布局
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        // 获取 UsbManager 系统服务实例
        mUsbManager = (UsbManager) getSystemService(USB_SERVICE);

        // 为“启动摄像头”按钮设置点击监听器
        binding.startButton.setOnClickListener(v -> {
            binding.statusText.setText("正在直接打开设备...");
            findAndDirectlyOpenCamera();
        });

        // 为“停止摄像头”按钮设置点击监听器
        binding.stopButton.setOnClickListener(v -> {
            binding.statusText.setText("摄像头已停止");
            stopCamera();
        });

        // 为 SurfaceView 设置生命周期回调，以便将 Surface 传递给原生层
        binding.surfaceView.getHolder().addCallback(new SurfaceHolder.Callback() {
            @Override
            public void surfaceCreated(@NonNull SurfaceHolder holder) {
                Log.i("xulong", "Surface created. Passing to Native...");
                // 【必须】将 surface 传递给 C++ 层
                setSurface(holder.getSurface());
            }

            @Override
            public void surfaceChanged(@NonNull SurfaceHolder holder, int format, int width, int height) {
                // 有些时候需要在 change 中再次设置，或者更新尺寸
                setSurface(holder.getSurface());
            }

            @Override
            public void surfaceDestroyed(@NonNull SurfaceHolder holder) {
                setSurface(null); // 释放引用
            }
        });

    }

    /**
     * 查找指定的USB设备并直接尝试打开它。
     * 此方法利用了App的系统级权限，绕过了标准的用户权限请求流程。
     */
    private void findAndDirectlyOpenCamera() {
        UsbDevice usbDevice = null;
        HashMap<String, UsbDevice> deviceList = mUsbManager.getDeviceList();

        // 遍历所有连接的USB设备，寻找匹配的摄像头
        for (UsbDevice device : deviceList.values()) {
            if (device.getVendorId() == VENDOR_ID && device.getProductId() == PRODUCT_ID) {
                usbDevice = device;
                Log.i(TAG, "找到指定USB摄像头: " + device.getDeviceName());
                break;
            }
        }

        if (usbDevice == null) {
            binding.statusText.setText("未找到摄像头");
            Toast.makeText(this, "未找到指定的USB摄像头", Toast.LENGTH_SHORT).show();
            return;
        }

        // --- 核心逻辑：作为系统App，直接调用 openDevice() ---
        Log.i(TAG, "作为系统App，正在尝试直接打开设备...");
        mConnection = mUsbManager.openDevice(usbDevice);

        if (mConnection != null) {
            // 成功获取到设备连接
            int fd = mConnection.getFileDescriptor();
            Log.i(TAG, "设备直接打开成功! 文件描述符: " + fd);
            binding.statusText.setText("摄像头运行中...");

            // 将文件描述符和设备ID传递给原生层，启动数据流
            startCameraStream(getAssets(),fd, usbDevice.getVendorId(), usbDevice.getProductId());
        } else {
            // 如果 openDevice() 仍然返回 null，说明存在无法绕过的内核或HAL层锁定
            Log.e(TAG, "设备直接打开失败！UsbManager.openDevice() 返回 null。");
            binding.statusText.setText("直接打开设备失败！");
            Toast.makeText(this, "直接打开设备失败，请检查系统日志或联系硬件厂商。", Toast.LENGTH_LONG).show();
        }
    }


    /**
     * 停止摄像头数据流并释放所有相关资源。
     */
    private void stopCamera() {
        // 通知原生层停止工作
        stopCameraStream();

        // 关闭Java层的USB设备连接
        if (mConnection != null) {
            mConnection.close();
            mConnection = null;
            Log.i(TAG, "设备连接已关闭");
        }
    }

    /**
     * Activity销毁时的清理工作。
     */
    @Override
    protected void onDestroy() {
        super.onDestroy();
        // 确保在App退出时，所有资源都被正确释放
        stopCamera();
    }

}