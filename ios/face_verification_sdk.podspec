Pod::Spec.new do |s|
  s.name = 'face_verification_sdk'
  s.version = '0.1.2'
  s.summary = 'On-device face verification for Flutter.'
  s.homepage = 'https://github.com/Tencent/ncnn'
  s.license = { :type => 'See THIRD_PARTY.md' }
  s.author = 'Face Verification SDK contributors'
  s.source = { :path => '.' }
  s.platform = :ios, '13.0'
  s.dependency 'Flutter'
  s.source_files = 'Classes/**/*.{h,m,mm,cpp}'
  s.vendored_frameworks = 'Vendor/*.xcframework'
  s.libraries = 'c++'
  s.pod_target_xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++17',
    'GCC_ENABLE_CPP_EXCEPTIONS' => 'YES',
    'GCC_ENABLE_CPP_RTTI' => 'NO',
    'HEADER_SEARCH_PATHS[sdk=iphoneos*]' => '$(inherited) "$(PODS_TARGET_SRCROOT)/Vendor/ncnn.xcframework/ios-arm64/Headers"',
    'HEADER_SEARCH_PATHS[sdk=iphonesimulator*]' => '$(inherited) "$(PODS_TARGET_SRCROOT)/Vendor/ncnn.xcframework/ios-arm64_x86_64-simulator/Headers"',
    'DEFINES_MODULE' => 'YES'
  }
  s.user_target_xcconfig = {
    'OTHER_LDFLAGS' => '$(inherited) -Wl,-u,_fv_abi_version -Wl,-u,_fv_create -Wl,-u,_fv_destroy -Wl,-u,_fv_load -Wl,-u,_fv_analyze'
  }
end
