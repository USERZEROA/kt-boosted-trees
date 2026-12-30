"""Build a fresh, source-only pyKT runtime from a separately obtained checkout.

Use --mode archive with the base commit, or --mode tag / tag-cpu with
the tag commit. The upstream mode copies the unmodified base. No fetch,
existing output replacement, metadata rewrite, launcher or data access.
Use only where the upstream terms allow local preparation.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re

TAG = "b892c14f1b2b45eb8bc2714930fc903342ba1991"
BASE = "ccbaf37b07e3e7ff7b2415475b2faacb967d54ea"

# Input digests for ordinary Python files in the two package snapshots.
# A dash denotes absence. The third column pins the reconstructed bytes.
MANIFEST = """pykt/config/__init__.py 6a83725a98861f86211a9e19dda257f2e868b8a42a5ecd4a3ccf3568e28929f1 6a83725a98861f86211a9e19dda257f2e868b8a42a5ecd4a3ccf3568e28929f1 6a83725a98861f86211a9e19dda257f2e868b8a42a5ecd4a3ccf3568e28929f1
pykt/config/config.py 9b87ad052402995f228855c55d37b00291f3e6617672dc16448d895136ffa432 aa832f5fec3bdfef60b23c351645f8d231eec864cf6672db3f88ad23c39e3516 aa832f5fec3bdfef60b23c351645f8d231eec864cf6672db3f88ad23c39e3516
pykt/__init__.py dfe7486efb770dbe10f60e18b5dc6402f211fcea2660a29522218bc508a2b20c dfe7486efb770dbe10f60e18b5dc6402f211fcea2660a29522218bc508a2b20c dfe7486efb770dbe10f60e18b5dc6402f211fcea2660a29522218bc508a2b20c
pykt/datasets/__init__.py b912db1bd69198748e460754853c44943e72db294ea7f85173cffea6e5cf1d34 b912db1bd69198748e460754853c44943e72db294ea7f85173cffea6e5cf1d34 b912db1bd69198748e460754853c44943e72db294ea7f85173cffea6e5cf1d34
pykt/datasets/atdkt_dataloader.py - 3f7e34b39f74384e9ab8625a050a3c189fa0ba020766855be0bf9f325b266659 3f7e34b39f74384e9ab8625a050a3c189fa0ba020766855be0bf9f325b266659
pykt/datasets/data_loader.py 17f590f1006cb06261c6c8d07b8e4bbb6385ce04769bf52229eee1ea6a4ef714 711ce97aaac210f9ac341e5e135b233cb87a646a2a9fee13bc35b43acdebca29 711ce97aaac210f9ac341e5e135b233cb87a646a2a9fee13bc35b43acdebca29
pykt/datasets/dimkt_dataloader.py - 95af6795364edbf752d0a5e7ee975bb76bd501e5bb39943e72b2446b97b1d0d4 95af6795364edbf752d0a5e7ee975bb76bd501e5bb39943e72b2446b97b1d0d4
pykt/datasets/dkt_forget_dataloader.py a3933c83dcde3fa0c7937d297a8022a66e7bd57f0ede82beafb22884a7939a5b 797f63c1cadea0d2ea4976b90bd7614383167d44a45f28c1cc6aa12bc3f2781b 797f63c1cadea0d2ea4976b90bd7614383167d44a45f28c1cc6aa12bc3f2781b
pykt/datasets/init_dataset.py 2153d963defbcf6933703c7547d028c6ea3182a3853bad9d1b4c7600e7a8ad66 181412f43afcfb36dd5c771003b8b1e99aa0aeec4eafc5dc425d61da8905b16c 181412f43afcfb36dd5c771003b8b1e99aa0aeec4eafc5dc425d61da8905b16c
pykt/datasets/lpkt_dataloader.py d9452776d22db64c54e038ca7c239a3bf06ecd8550781760040b983a9b12cf62 73cfe902c6c4bd52b46b4807f88e108d3df5eb8a89a7329466779c524a640ffb 73cfe902c6c4bd52b46b4807f88e108d3df5eb8a89a7329466779c524a640ffb
pykt/datasets/lpkt_utils.py 85da94485a69807ccbff2bf2a464fe5fd888357c6ac0f9fc68ff2d4f480c4757 d6176d65ba076f148530f73cde60d7cae188c2474207c9c2bcf36db77af3d8fd d6176d65ba076f148530f73cde60d7cae188c2474207c9c2bcf36db77af3d8fd
pykt/datasets/mockt_data_loader.py - 07e1ee8ed0e8d84d32b1ab710114db467a4ee1775d9614a8921d0fe286797e21 07e1ee8ed0e8d84d32b1ab710114db467a4ee1775d9614a8921d0fe286797e21
pykt/datasets/pretrain_mapping_utils.py - 116090bb5091cad139fa9cd099b6d0d1d6e383eb6d4611d80dbb9345b0c28286 116090bb5091cad139fa9cd099b6d0d1d6e383eb6d4611d80dbb9345b0c28286
pykt/datasets/pretrain_utils.py - f88fa15a6596b3d062ea3e13d67bc2372b1cf90c3f365c997e6a266c0e461ef0 f88fa15a6596b3d062ea3e13d67bc2372b1cf90c3f365c997e6a266c0e461ef0
pykt/datasets/que_data_loader.py 6ca8d450a9921628f4525715a6d8c6a910428382924c12d80ef27485965e90ec 9fb90c673cdb76350096caa1c63ef35f351d592b3c5d10ff7f6b364e322cc82c 9fb90c673cdb76350096caa1c63ef35f351d592b3c5d10ff7f6b364e322cc82c
pykt/datasets/que_data_loader_promptkt.py - 598a61a398e9856833231736df13f0684180710329fc52f989f3c0532fa90bfb 598a61a398e9856833231736df13f0684180710329fc52f989f3c0532fa90bfb
pykt/models/QueGraphLearing.py - f79846c16595f28237ec3b7190b65d4575fd092edde85b12df8f3f027b871c05 f79846c16595f28237ec3b7190b65d4575fd092edde85b12df8f3f027b871c05
pykt/models/SFM_CL_model.py - b70526cc6d256f41f7ee9957b1bf0be0b5df96a1af6c7474c4d81e3f0eb6b914 b70526cc6d256f41f7ee9957b1bf0be0b5df96a1af6c7474c4d81e3f0eb6b914
pykt/models/SkillGraphLearning.py - 3a9bdc6d910fb294342bb82da1f85dfbac9a9fce594bb0fa52faa5c86a95d4b4 3a9bdc6d910fb294342bb82da1f85dfbac9a9fce594bb0fa52faa5c86a95d4b4
pykt/models/__init__.py ef222680801b879dd5627de970410e74492b9243d6f342bd4a7efebe73d971b8 205fb3a7863835950c542389d69e32ea50c66f15f75112ae181897ef8ab97f44 205fb3a7863835950c542389d69e32ea50c66f15f75112ae181897ef8ab97f44
pykt/models/akt.py bba6eef192264035020e723ee5169865718b8fbec6f4373073ce0514a55f4ce9 bba6eef192264035020e723ee5169865718b8fbec6f4373073ce0514a55f4ce9 bba6eef192264035020e723ee5169865718b8fbec6f4373073ce0514a55f4ce9
pykt/models/akt_enhance_pro_qid.py - 3c7abc63c31a6a1b53448b83b9acbab2a9bb0ae42dbb017a9db2bc8299152e5a 3c7abc63c31a6a1b53448b83b9acbab2a9bb0ae42dbb017a9db2bc8299152e5a
pykt/models/akt_que.py 134c63346b6186d9a87cd24fca8fe3ec2a054eba51998e99e49e07a7098adf48 134c63346b6186d9a87cd24fca8fe3ec2a054eba51998e99e49e07a7098adf48 134c63346b6186d9a87cd24fca8fe3ec2a054eba51998e99e49e07a7098adf48
pykt/models/atdkt.py - 6a943baa88d569e3a37e042179f084419c783b3189a472f1ed66441771c81140 6a943baa88d569e3a37e042179f084419c783b3189a472f1ed66441771c81140
pykt/models/atkt.py 7b6172003ad2830f27dd511c5eb919258f3c724d8141c1bb45604d69e7688a66 7b6172003ad2830f27dd511c5eb919258f3c724d8141c1bb45604d69e7688a66 7b6172003ad2830f27dd511c5eb919258f3c724d8141c1bb45604d69e7688a66
pykt/models/cdfkt.py - f336e5011bb3c8ac926b342ad14fb546dc8cb899de565514711b70ac92b165af f336e5011bb3c8ac926b342ad14fb546dc8cb899de565514711b70ac92b165af
pykt/models/cgmkt.py - e4c2cb8d410ef1c470bbdfc7c6019dd16e1721b878e8570ffb3a4af4a19e7403 e4c2cb8d410ef1c470bbdfc7c6019dd16e1721b878e8570ffb3a4af4a19e7403
pykt/models/cskt.py - 448639b2eb807d7bdecaa02c8f6546b4d0eb2ab65ccd524f0e30d58387913433 448639b2eb807d7bdecaa02c8f6546b4d0eb2ab65ccd524f0e30d58387913433
pykt/models/datakt.py - 802c98d13713dfe63ae7f36184b714ea89c96d6b03d9c9d4907eaf0818284b9f 802c98d13713dfe63ae7f36184b714ea89c96d6b03d9c9d4907eaf0818284b9f
pykt/models/deep_irt.py 86eeb8f2576505cdccbf9747a8df911e7783bb091bb7b2f4fc34158b7c924730 86eeb8f2576505cdccbf9747a8df911e7783bb091bb7b2f4fc34158b7c924730 86eeb8f2576505cdccbf9747a8df911e7783bb091bb7b2f4fc34158b7c924730
pykt/models/denoisekt.py - 8a981f535fb2771ce4a98cd9f497e4f7fa2883be3f756d6df18029a4790a525b 8a981f535fb2771ce4a98cd9f497e4f7fa2883be3f756d6df18029a4790a525b
pykt/models/dimkt.py - 7ff54f5e168b6b02bcda145675206248411dca33f47fa61a5a93f82a283f9091 7ff54f5e168b6b02bcda145675206248411dca33f47fa61a5a93f82a283f9091
pykt/models/dkt.py d6bc51dd70084301619560240a4ba49920e0278448984196fe886dd3993baae6 d6bc51dd70084301619560240a4ba49920e0278448984196fe886dd3993baae6 d6bc51dd70084301619560240a4ba49920e0278448984196fe886dd3993baae6
pykt/models/dkt_enhance_pro.py - 1272504641a14791f0e04c1cad88d3e7195083942450fa0de5c29d8420547faa 1272504641a14791f0e04c1cad88d3e7195083942450fa0de5c29d8420547faa
pykt/models/dkt_forget.py 1c889c5aa9155cfee924f243beeed2c15f6931f8faaa186cecebe8e10b3aa070 1b8ef552440d206d9df76995c0820904b6d582193d9771b433f7917ca57c293b 1b8ef552440d206d9df76995c0820904b6d582193d9771b433f7917ca57c293b
pykt/models/dkt_plus.py 10b33e65748726b438ab803e56c7b8e705df46c118d0fd379e4cd3e2ec5c058c 10b33e65748726b438ab803e56c7b8e705df46c118d0fd379e4cd3e2ec5c058c 10b33e65748726b438ab803e56c7b8e705df46c118d0fd379e4cd3e2ec5c058c
pykt/models/dkt_que.py 8bb1d98e50204962e7fe2a965039737d58037fb7ad0d56038067d4bcb3404a8d - -
pykt/models/dkvmn.py 28b42859bc4210682efaf3492fdf6edb3c3e37b8466ccaac041c3018c48fd77c 28b42859bc4210682efaf3492fdf6edb3c3e37b8466ccaac041c3018c48fd77c 28b42859bc4210682efaf3492fdf6edb3c3e37b8466ccaac041c3018c48fd77c
pykt/models/dkvmn_enhance_pro.py - 059ea5800736155309f16c2b830b086d12d5b6ed28c535924e1fbaa7f3f26358 059ea5800736155309f16c2b830b086d12d5b6ed28c535924e1fbaa7f3f26358
pykt/models/dtransformer.py - 81ecc17dc84366841eb1a9f695a32d3fbb70420c0bb318474ba65b4c9f2f23c3 81ecc17dc84366841eb1a9f695a32d3fbb70420c0bb318474ba65b4c9f2f23c3
pykt/models/evaluate_model.py 2c4e11a7a247df647e61d41eebeff3574f5ae76b12309c47c4e19b6cfa54dd84 0bbcafca8ac265d852b7b692f2afaa3d655d585fa3dc898887a1e5b13735b522 0bbcafca8ac265d852b7b692f2afaa3d655d585fa3dc898887a1e5b13735b522
pykt/models/extrakt.py - cead267c3a5634e9e7d48c197ed918d491fce19886b631e01f76f8bd8df5f333 cead267c3a5634e9e7d48c197ed918d491fce19886b631e01f76f8bd8df5f333
pykt/models/fa_kt.py - 68fc80d0643d4d1b866b687323d2a857a43a1385813be370386eabc7de3ebea7 68fc80d0643d4d1b866b687323d2a857a43a1385813be370386eabc7de3ebea7
pykt/models/fluckt.py - 25e455015764b3a664d351fe68c7e0658c83b91cf680805a37ad0d75237f9b2b 25e455015764b3a664d351fe68c7e0658c83b91cf680805a37ad0d75237f9b2b
pykt/models/folibikt.py - 0ba990355f8d543d95878062a356b725baf25825c26ee77496acbda05f5fe9d4 0ba990355f8d543d95878062a356b725baf25825c26ee77496acbda05f5fe9d4
pykt/models/gkt.py 77d1f25eebed14a67936c32d031178191d50efbc1c5f15f32324315ba290a952 77d1f25eebed14a67936c32d031178191d50efbc1c5f15f32324315ba290a952 77d1f25eebed14a67936c32d031178191d50efbc1c5f15f32324315ba290a952
pykt/models/gkt_utils.py 5fc3943f6ea45674888f281436e844def5ec87ce6e3b1cf016b3be4c8e0f1669 5fc3943f6ea45674888f281436e844def5ec87ce6e3b1cf016b3be4c8e0f1669 5fc3943f6ea45674888f281436e844def5ec87ce6e3b1cf016b3be4c8e0f1669
pykt/models/hawkes.py 7797bc49d11ab13909765275fa61d6c74a7008295dd97114038bd668ddbcb118 bc8ade00b5f5f5b747a91c05af5ed12d967e79fa89012382d260b3f9c7f1a332 bc8ade00b5f5f5b747a91c05af5ed12d967e79fa89012382d260b3f9c7f1a332
pykt/models/hcgkt.py - b5e0742faf3549aedf935a2f0ebb0d5d9d5f8c7ebf8b85b98b9c4547f3698fa0 b5e0742faf3549aedf935a2f0ebb0d5d9d5f8c7ebf8b85b98b9c4547f3698fa0
pykt/models/iekt.py 885ed035d05f18617523e1de0b911bb2e8d86548ee39ed6e70c8d8ba8922c654 885ed035d05f18617523e1de0b911bb2e8d86548ee39ed6e70c8d8ba8922c654 35f371aa2af0ac9bd1e278d7cfd0212da818f062aa3d5c060642850632866536
pykt/models/iekt_ce.py 5a0c491abffa96cfa0fb4eaacdbb35c28c9d484acb737733d6f79c3d830780aa 5a0c491abffa96cfa0fb4eaacdbb35c28c9d484acb737733d6f79c3d830780aa 5a0c491abffa96cfa0fb4eaacdbb35c28c9d484acb737733d6f79c3d830780aa
pykt/models/iekt_utils.py 157d001aefdd6d59ae92773470e3a80256912c3e0393c724bf6e77a40facee71 157d001aefdd6d59ae92773470e3a80256912c3e0393c724bf6e77a40facee71 157d001aefdd6d59ae92773470e3a80256912c3e0393c724bf6e77a40facee71
pykt/models/init_model.py 90ec1721704817cd290dcaea7aa5197a7e1bb89fa08d42015c17c9de96098b09 e8f70e9c0b244897d220756599e7efb003cf28cda12d95c3b1793e506775c975 e8f70e9c0b244897d220756599e7efb003cf28cda12d95c3b1793e506775c975
pykt/models/init_model4promptkt.py - 4c5231cfaf70211f6f25145098a499e95a1bdb3f6d40d452f5528945b6e2d9de 4c5231cfaf70211f6f25145098a499e95a1bdb3f6d40d452f5528945b6e2d9de
pykt/models/kqn.py af0ed2a578ba525a93f7e5217304e95704de3369ec51571e0e3e622d9ba550cf af0ed2a578ba525a93f7e5217304e95704de3369ec51571e0e3e622d9ba550cf af0ed2a578ba525a93f7e5217304e95704de3369ec51571e0e3e622d9ba550cf
pykt/models/lefokt_akt.py - b8ee616bc7eb154c33822c23d80d9654f75630d6e787465e2322d80ddf045e18 b8ee616bc7eb154c33822c23d80d9654f75630d6e787465e2322d80ddf045e18
pykt/models/loss.py ba533ff3741169599ee9857dd54c162351edf07d3cda1888c74a5ec7ea5fea34 ba533ff3741169599ee9857dd54c162351edf07d3cda1888c74a5ec7ea5fea34 ba533ff3741169599ee9857dd54c162351edf07d3cda1888c74a5ec7ea5fea34
pykt/models/lpkt.py 4fdd12751ad294978ed2dfeea3d7fb861b8d3d91261aa98ffe8cb8e0445fc33b 7ed07aaedf723343d1de869b8f935bd568a6ed718863d35b13c0bf35b98fa17c 7ed07aaedf723343d1de869b8f935bd568a6ed718863d35b13c0bf35b98fa17c
pykt/models/lpkt_utils.py a190cffba8787015fe81121a9d49764d817213500a069c69ff0c7ab8d316652a 013d2e1c6415913337b86fb765c89fa1cad2f981bf78df260beb70f688e71e16 013d2e1c6415913337b86fb765c89fa1cad2f981bf78df260beb70f688e71e16
pykt/models/mockt.py - de2a66f98e163164bfcfcc60af60df6bf9f06765f44cb21de630f7b278c63f31 de2a66f98e163164bfcfcc60af60df6bf9f06765f44cb21de630f7b278c63f31
pykt/models/mtkt.py - ad657cd863480b7ef342e8cf5061cd8edde27e9c4ae4e5ee29701d555189a610 ad657cd863480b7ef342e8cf5061cd8edde27e9c4ae4e5ee29701d555189a610
pykt/models/promptkt.py - df5cdf9f8329a2d6dc4b0a417180533a39dee0c8dbe06a755d660ab6a88154ef df5cdf9f8329a2d6dc4b0a417180533a39dee0c8dbe06a755d660ab6a88154ef
pykt/models/qdkt.py c6b3a1bb52153feb4386bbac2bb546cc488dcb73be2bc80a2d71bdf2ee6260ad 34d2b76a767916bacac1894c34d4ec414d22d8794d107a5972e88d3b3ecd8b8c 34d2b76a767916bacac1894c34d4ec414d22d8794d107a5972e88d3b3ecd8b8c
pykt/models/qikt.py - 289ca67d27723ede4ef32db99dc34b918e62e6242785e98bc7a62fca0111e0e1 289ca67d27723ede4ef32db99dc34b918e62e6242785e98bc7a62fca0111e0e1
pykt/models/que_base_model.py e211fc9c90319235af088a934f21d70f23538617a5bb2fbbf2e8a0ce37a65561 b6d24c5d6036309b7c2c9091305275ad4b97034a604721f9fdaf4dd63212dd1b 3a52c7b219d824891289223acee062d3c052841d0c70e18dfa778ea6f7f8ae00
pykt/models/rekt.py - e8edcbdf6c62d976ee8639450cd39d5c3e1503448c17974950199fa146262e57 e8edcbdf6c62d976ee8639450cd39d5c3e1503448c17974950199fa146262e57
pykt/models/rkt.py - 7d7a3aecea4ed4954579230165b3d780b6934954a9fec0c873f67a6d652499ff 7d7a3aecea4ed4954579230165b3d780b6934954a9fec0c873f67a6d652499ff
pykt/models/robustkt.py - e0bdc141006e3fe4ab501fbf521cacc0b9b1401ea5a5873d6eca90ece86862dc e0bdc141006e3fe4ab501fbf521cacc0b9b1401ea5a5873d6eca90ece86862dc
pykt/models/saint.py 821d2c25d2641c9914da43ccf07b4f9661e7e0e326ac8b4b10bfba45246e2d67 821d2c25d2641c9914da43ccf07b4f9661e7e0e326ac8b4b10bfba45246e2d67 821d2c25d2641c9914da43ccf07b4f9661e7e0e326ac8b4b10bfba45246e2d67
pykt/models/saint_plus_plus.py 8833f4a9b64663afa3bfcb53a1d80c05c0aa6eaaa53d83be5c3c8d7274d572f5 8833f4a9b64663afa3bfcb53a1d80c05c0aa6eaaa53d83be5c3c8d7274d572f5 8833f4a9b64663afa3bfcb53a1d80c05c0aa6eaaa53d83be5c3c8d7274d572f5
pykt/models/sakt.py 5c7c28b4cd19e680577e409d76b67f191f5a51725744eb6a94b71face5423649 5c7c28b4cd19e680577e409d76b67f191f5a51725744eb6a94b71face5423649 5c7c28b4cd19e680577e409d76b67f191f5a51725744eb6a94b71face5423649
pykt/models/sakt_enhance_pro.py - 1281147d884aa4f5be15c13d20cff75849150aca5a5b979ea29d636dc02e5c1b 1281147d884aa4f5be15c13d20cff75849150aca5a5b979ea29d636dc02e5c1b
pykt/models/simplekt.py - 049d583430aa5ee3caed8846382e3762c90a544a8d93b230573c8f7028a4f082 049d583430aa5ee3caed8846382e3762c90a544a8d93b230573c8f7028a4f082
pykt/models/simplekt_enhance_pro_qid.py - 2941e8f8f859894ff2122c2246d49e3ccca86f2328b24a6d5e30549c0296043b 2941e8f8f859894ff2122c2246d49e3ccca86f2328b24a6d5e30549c0296043b
pykt/models/skvmn.py 6d46c3dc2336093863188a0b8519d77e0813f0edecf33e7e70ecad6c37925011 72776d84882ef10b741712cd23354a5a5a87354010bc69aff9b3ed4314175528 72776d84882ef10b741712cd23354a5a5a87354010bc69aff9b3ed4314175528
pykt/models/sparsekt.py - b10a203d22f831e1ff3e61f7d13e0d788591ae28df606233dda24cc889acb581 b10a203d22f831e1ff3e61f7d13e0d788591ae28df606233dda24cc889acb581
pykt/models/stablekt.py - c3f8075030603505afd59d68dd2290b1c540e8352be803cb26bba61d11366ff5 c3f8075030603505afd59d68dd2290b1c540e8352be803cb26bba61d11366ff5
pykt/models/train_model.py 5156afd71ecf05fe3c701617b88831522cc6c8d5d125f631ded4139380df859f 70e16b6ab8f81a2c78d61990af2c959ae148a17aedb5c921a38dcde3129d50de 70e16b6ab8f81a2c78d61990af2c959ae148a17aedb5c921a38dcde3129d50de
pykt/models/train_model4promptkt.py - d294e1d2ce5f7e71fe819a065e1983f73a4c0bb45c4936cd0118bfca9ad88ebd d294e1d2ce5f7e71fe819a065e1983f73a4c0bb45c4936cd0118bfca9ad88ebd
pykt/models/ukt.py - edf78e409e19d7aaf70d8450bab8e10254928cd72f224bac1974b12a0e7c4d55 edf78e409e19d7aaf70d8450bab8e10254928cd72f224bac1974b12a0e7c4d55
pykt/models/utils.py 7e98c9dbd660ad367e4b8798ff7195f9c48d96429695362771c8abebc3ca3c37 7e98c9dbd660ad367e4b8798ff7195f9c48d96429695362771c8abebc3ca3c37 7e98c9dbd660ad367e4b8798ff7195f9c48d96429695362771c8abebc3ca3c37
pykt/preprocess/__init__.py 6a82e658aa3bf54f21cdf83b654f4adecd7238d2f73bdc8c67e9939286bdb1b0 6a82e658aa3bf54f21cdf83b654f4adecd7238d2f73bdc8c67e9939286bdb1b0 6a82e658aa3bf54f21cdf83b654f4adecd7238d2f73bdc8c67e9939286bdb1b0
pykt/preprocess/aaai2022_competition.py - 3aca9cede8e0907d4cd589ddae990baf0adf8bac068678be560016d053796cbf 3aca9cede8e0907d4cd589ddae990baf0adf8bac068678be560016d053796cbf
pykt/preprocess/algebra2005_preprocess.py a17f28ecf5639e341e84f13a8952fd2508d6b2ed9923b9f306a74d7a12c2accb 71f79d523e8d85b8d4f2439d9f43da22c8de9b78128bb910cf780d3993d8c338 c1a1b0542ce7619b512d9a0017133a18db622207db1d1ce16d4627f8e0c47b83
pykt/preprocess/assist2009_preprocess.py 83698fe57afb335f26aae128e7be17b405b2e254a30ded982902add5d37be7d0 a598246ed5212dac6f04d67d569e821b17d7dab2a08223baa065b5feac67177a a598246ed5212dac6f04d67d569e821b17d7dab2a08223baa065b5feac67177a
pykt/preprocess/assist2012_preprocess.py 95008c0dfe753ab411c04ec4fd2eea62ea47126a60aa5a917828bbd77fc9ab30 326dfd0553a4b5547194570dcdef4c445ecde2d158701d37a050e7d6704f3d40 326dfd0553a4b5547194570dcdef4c445ecde2d158701d37a050e7d6704f3d40
pykt/preprocess/assist2015_preprocess.py 814f8072062e7043da9285282bad09f1fdbce859449ba8c8a13497df539488a0 f78fe6c28dad775f6c8b976aab11108462eee262fb8f7f2a73adffad15eff63d f78fe6c28dad775f6c8b976aab11108462eee262fb8f7f2a73adffad15eff63d
pykt/preprocess/assist2017_preprocess.py f32e0af6819fd381d7de2c7478e0c86704af850cae5fac773a2f0cce440d2181 f3505a87e88e7702bbf8c114d85374c593bb22234a7fd40e4301e0958635bdda f3505a87e88e7702bbf8c114d85374c593bb22234a7fd40e4301e0958635bdda
pykt/preprocess/bridge2algebra2006_preprocess.py 0d30a1ec304f14018c2cb4a92ff1210d2829b991c754bdecd31eb2acefa7638a 0d30a1ec304f14018c2cb4a92ff1210d2829b991c754bdecd31eb2acefa7638a 6478abb9e7e06ab3d2b3d0b9e9c6bb26f95cd754b3006a48db5a8def3e8f9ca1
pykt/preprocess/data_proprocess.py 3298cb3d65c7b812e4183542c060861ed260a8c0c1c501f18c03c057cb533433 4281cf0738942ea8fa0d7449126a5f340aa181a3de16dcadfb6bcf994e8fc952 4281cf0738942ea8fa0d7449126a5f340aa181a3de16dcadfb6bcf994e8fc952
pykt/preprocess/ednet_preprocess.py 435e7f1e3ad089951710f7491866b55bcce6eb2d7066986e4449a530c5d49173 4875dc5c6241e77f33f025192277484f0b8209551a6013afe7dd84cb4825b967 4875dc5c6241e77f33f025192277484f0b8209551a6013afe7dd84cb4825b967
pykt/preprocess/junyi2015_preprocess.py 0248f109697cae38e293c6ab68e743f15fc1918e7d16805fe2cdfa92e091cc1b a22164b15bd315a960283b78619628df10484a8b961446a9d4d437dcf9a02bfe a22164b15bd315a960283b78619628df10484a8b961446a9d4d437dcf9a02bfe
pykt/preprocess/nips_task34_preprocess.py ee59c10c082397bdd20db21e3889f20770cce753e3f9664f72e2ef84650b1308 ee59c10c082397bdd20db21e3889f20770cce753e3f9664f72e2ef84650b1308 ee59c10c082397bdd20db21e3889f20770cce753e3f9664f72e2ef84650b1308
pykt/preprocess/poj_preprocess.py 10a16f976cf8381e99220ccf6564c00a83b4542ec6f6d4cefba7df9bfd174c89 46d26225e0e96601d9802a2770e9ddeee124c6f6db65d0ef3649828bcdefaeb8 46d26225e0e96601d9802a2770e9ddeee124c6f6db65d0ef3649828bcdefaeb8
pykt/preprocess/slepemapy_preprocess.py f6fd9fdf363cdb58664ccb6ceda18a69b852c7150de9271271d1e4e2b56a1a21 cf493802c842a186e55aad219f44255c94df255f3124c1b45f98643c8bbaac35 cf493802c842a186e55aad219f44255c94df255f3124c1b45f98643c8bbaac35
pykt/preprocess/split_datasets.py 37c19ccf7fe1250074f21373e28347296d8d552ae3de123e91bd7ed6934a5600 83d6047474ec01d32750c48c8e506883eb6bf233e81aa9e895807f565e60a2b7 83d6047474ec01d32750c48c8e506883eb6bf233e81aa9e895807f565e60a2b7
pykt/preprocess/split_datasets_que.py 1f5e7a4fdd3e0db26aa69bf5dc63296b615fb7174e4435ef046eef63d9941101 1f5e7a4fdd3e0db26aa69bf5dc63296b615fb7174e4435ef046eef63d9941101 1f5e7a4fdd3e0db26aa69bf5dc63296b615fb7174e4435ef046eef63d9941101
pykt/preprocess/statics2011_preprocess.py ac0bab45c26a4cc9519be95c4f368109ed4ce8a4aff567af43cf2fd852348b06 ac0bab45c26a4cc9519be95c4f368109ed4ce8a4aff567af43cf2fd852348b06 ac0bab45c26a4cc9519be95c4f368109ed4ce8a4aff567af43cf2fd852348b06
pykt/preprocess/utils.py 3899c3f8e1239ce013f06b7a5ef92f6b4c7972d2ae759dd30e15d1678a010299 3899c3f8e1239ce013f06b7a5ef92f6b4c7972d2ae759dd30e15d1678a010299 3899c3f8e1239ce013f06b7a5ef92f6b4c7972d2ae759dd30e15d1678a010299
pykt/utils/__init__.py e36960c12713e86988332c5d2e1efa24fee9f4bfa010b3d60b057d0329633072 e36960c12713e86988332c5d2e1efa24fee9f4bfa010b3d60b057d0329633072 e36960c12713e86988332c5d2e1efa24fee9f4bfa010b3d60b057d0329633072
pykt/utils/utils.py 6d96895c0203cfa214e5183346faceec64f44bb278502a28f8b8bda1d8f5fd4d 6d96895c0203cfa214e5183346faceec64f44bb278502a28f8b8bda1d8f5fd4d 6d96895c0203cfa214e5183346faceec64f44bb278502a28f8b8bda1d8f5fd4d
pykt/utils/wandb_utils.py fc824e562a3475e3b6d0bccb67ccf32168066ce924a609f2753c56c756f5ced4 4bef88138ba319fc50c80b37e3511d6547d9eac4a39d0bc4e813a801c024ca8e 4bef88138ba319fc50c80b37e3511d6547d9eac4a39d0bc4e813a801c024ca8e"""
A = "pykt/models/iekt.py"
B = "pykt/models/que_base_model.py"
C = "pykt/preprocess/algebra2005_preprocess.py"
D = "pykt/preprocess/bridge2algebra2006_preprocess.py"
L = "pykt/datasets/que_data_loader.py"

def require(ok, why):
    if not ok:
        raise ValueError(why)

def digest(b):
    return sha256(b).hexdigest()

def once(raw, old, new):
    require(raw.count(old) == 1, "unexpected token count")
    return raw.replace(old, new, 1)

def change(name, raw, mode):
    if mode == "tag-cpu" and name == L:
        return once(raw, b"from torch.cuda import", b"from torch import")
    if mode != "archive" or name not in (A, B, C, D):
        return raw
    data = raw.splitlines(keepends=True)
    i = {A: 127, B: 237, C: 34, D: 26}[name] - 1
    target = data[i].removesuffix(b"\n")
    if name == A:
        target = once(target, b"data['qseqs']", b"data_new['q']")
        target += b"  # local fix: data_new is on the model's device"
    elif name == B:
        target = once(target, b"= data", b"= {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in data.items()}")
        target += b"  # local fix: loader gives CPU tensors"
    else:
        left, sep, right = target.partition(b" = ")
        require(bool(sep), "assignment missing")
        target = once(left, b".loc[:, ", b"[") + sep + once(right, b".loc[:, ", b"[")
        target += b"  # local fix: pandas 3 string dtype"
    data[i] = target + b"\n"
    out = b"".join(data)
    return out.replace(b"\n", b"\r\n") if name == B else out

def specs(mode):
    require(mode in ("tag", "tag-cpu", "upstream", "archive"), "unknown snapshot")
    for line in MANIFEST.splitlines():
        rel, tag, base, fixed = line.split()
        expected = tag if mode.startswith("tag") else base
        if expected == "-":
            continue
        after = fixed if mode == "archive" else expected
        if mode == "tag-cpu" and rel == L:
            after = "dce580b26bf449439286771e7e3ece2d6826711dc8efb4ff7499ff0c71674ec7"
        yield rel, expected, after

def checked(raw, rel, start, end, mode):
    require(digest(raw) == start, "input digest mismatch for " + rel)
    out = change(rel, raw, mode)
    require(digest(out) == end, "output digest mismatch for " + rel)
    return out

def prepare(src, dest, mode):
    require(not dest.exists() and not dest.is_symlink(), "destination exists")
    src = src.resolve(strict=True)
    require(src not in dest.resolve().parents, "use a separate destination")
    files = {}
    for rel, start, end in specs(mode):
        p = src / rel
        require(p.is_file() and p.resolve(strict=True) == p, "missing or linked source " + rel)
        files[rel] = checked(p.read_bytes(), rel, start, end, mode)
    dest.mkdir(mode=0o700)
    (dest / "examples").mkdir()
    for rel, raw in files.items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(raw)
        require(digest(p.read_bytes()) == digest(raw), "write mismatch")
    print(mode, len(files), "Python files verified")

def self_test():
    for mode in ("tag", "tag-cpu", "upstream", "archive"):
        entries = list(specs(mode))
        require(len(entries) == len(set(x[0] for x in entries)), "duplicate source")
        require({A, L, B} <= {x[0] for x in entries}, "incomplete list")
        for rel, before, after in entries:
            require(re.fullmatch(r"pykt/[\w/]+\.py", rel), "invalid path")
            require(all(re.fullmatch("[0-9a-f]{64}", v) for v in (before, after)), "invalid hash")
    # Independent toy expressions exercise all substitutions without a checkout.
    for name, number, toy, want in (
        (A, 127, b"n = data['qseqs']", b"data_new['q']"),
        (B, 237, b"x = data", b"v.to(self.device)"),
        (C, 34, b"frame.loc[:, 't'] = frame.loc[:, 't']", b"frame['t']"),
        (D, 26, b"other.loc[:, 't'] = other.loc[:, 't']", b"other['t']"),
        (L, 1, b"from torch.cuda import item", b"from torch import item"),
    ):
        source = b"\n" * (number - 1) + toy + b"\n"
        mode = "tag-cpu" if name == L else "archive"
        result = change(name, source, mode)
        require(want in result and source != result, "substitution")
        require((b"\r\n" in result) == (name == B), "line endings")
        require(b".loc[:, " not in result, "partial column repair")
        checked(source, name, digest(source), digest(result), mode)
        for x, y in [(source + b"x", result), (source, result + b"x")]:
            try:
                checked(x, name, digest(source), digest(y), mode)
            except ValueError:
                continue
            raise AssertionError("modified bytes accepted")
    print("Synthetic transformations and rejection checks passed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--mode", choices=("archive", "upstream", "tag", "tag-cpu"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    if args.self_test and not any((args.mode, args.source, args.dest)):
        self_test()
    elif not args.self_test and all((args.mode, args.source, args.dest)):
        prepare(args.source, args.dest, args.mode)
    else:
        parser.error("choose --self-test alone or --mode with --source and --dest")
