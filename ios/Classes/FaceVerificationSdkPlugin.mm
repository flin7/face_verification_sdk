#import "FaceVerificationSdkPlugin.h"
#include "../../src/face_verification.h"

@implementation FaceVerificationSdkPlugin
+ (void)registerWithRegistrar:(NSObject<FlutterPluginRegistrar> *)registrar {
    (void)registrar;
    (void)fv_abi_version();
}
@end
