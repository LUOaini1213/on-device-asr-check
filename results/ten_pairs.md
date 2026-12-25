# Ten sentences before and after the text rules

Five sentences with digits and five others, drawn by the fixed seed. Condition: street noise, mild.
Spaces separate the units that are compared.

## 1. test-055

- Reference as written: 表演开始五分钟后，刮起了风，约一分钟后，风速达到了 70 公里/小时……紧接着又下起了雨，雨势如此之大，像针扎一样拍打在皮肤上，随后天上下起了冰雹，惊慌失措的人群尖叫着四散奔逃。
- Reference as compared: 表 演 开 始 五 分 钟 后 刮 起 了 风 约 一 分 钟 后 风 速 达 到 了 七 十 公 里 每 小 时 紧 接 着 又 下 起 了 雨 雨 势 如 此 之 大 像 针 扎 一 样 拍 打 在 皮 肤 上 随 后 天 上 下 起 了 冰 雹 惊 慌 失 措 的 人 群 尖 叫 着 四 散 奔 逃
- zipformer-int8 wrote: 表演开十五分钟后刮起了风因为一分钟后风速达到七十公里每小时紧接着又下起了雨雨是如此之大像针扎一样拍打在皮肤上随后天上下起了冰雹惊慌失措的人群尖叫着四战奔逃
  - as compared: 表 演 开 十 五 分 钟 后 刮 起 了 风 因 为 一 分 钟 后 风 速 达 到 七 十 公 里 每 小 时 紧 接 着 又 下 起 了 雨 雨 是 如 此 之 大 像 针 扎 一 样 拍 打 在 皮 肤 上 随 后 天 上 下 起 了 冰 雹 惊 慌 失 措 的 人 群 尖 叫 着 四 战 奔 逃
  - 6 errors in 77 units
- conformer-int8 wrote: 表演开始五分钟后刮起了风约一分钟后风速达到了七十公里每小时紧接着又下起了雨于是如此之大像针扎一样拍打在皮肤上随后天上下起了冰雹惊慌失措的人群尖叫着自战奔逃
  - as compared: 表 演 开 始 五 分 钟 后 刮 起 了 风 约 一 分 钟 后 风 速 达 到 了 七 十 公 里 每 小 时 紧 接 着 又 下 起 了 雨 于 是 如 此 之 大 像 针 扎 一 样 拍 打 在 皮 肤 上 随 后 天 上 下 起 了 冰 雹 惊 慌 失 措 的 人 群 尖 叫 着 自 战 奔 逃
  - 4 errors in 77 units
- whisper-small-int8 wrote: 表演開始五分鐘後,刮起了風,約一分鐘後,風速達到七十公里每小時,緊接著又下起了雨。於是如此之大,像掙扎一樣拍打在皮膚上,隨後貼上下起了冰袍。驚慌失蹤的人群尖叫著四散奔逃。
  - as compared: 表 演 开 始 五 分 钟 后 刮 起 了 风 约 一 分 钟 后 风 速 达 到 七 十 公 里 每 小 时 紧 接 着 又 下 起 了 雨 于 是 如 此 之 大 像 挣 扎 一 样 拍 打 在 皮 肤 上 随 后 贴 上 下 起 了 冰 袍 惊 慌 失 踪 的 人 群 尖 叫 着 四 散 奔 逃
  - 7 errors in 77 units

## 2. test-010

- Reference as written: 地壳近侧厚约 70 公里，远侧厚约 100 公里。
- Reference as compared: 地 壳 近 侧 厚 约 七 十 公 里 远 侧 厚 约 一 百 公 里
- zipformer-int8 wrote: 立刻进测后约七十公里远侧后约一百公里
  - as compared: 立 刻 进 测 后 约 七 十 公 里 远 侧 后 约 一 百 公 里
  - 6 errors in 18 units
- conformer-int8 wrote: 地壳近侧后约七十公里原测后院一百公里
  - as compared: 地 壳 近 侧 后 约 七 十 公 里 原 测 后 院 一 百 公 里
  - 5 errors in 18 units
- whisper-small-int8 wrote: 地壳尽测厚约70公里,原测厚约100公里
  - as compared: 地 壳 尽 测 厚 约 七 十 公 里 原 测 厚 约 一 百 公 里
  - 4 errors in 18 units

## 3. test-026

- Reference as written: 29 岁的 Malar Balasubramanian 医生在俄亥俄州辛辛那提市以北约 15 英里的郊区布鲁艾施被发现，她被找到时身穿 T 恤衫和内裤，躺在路边的地上，看上去服用了大量药物。
- Reference as compared: 二 十 九 岁 的 malar balasubramanian 医 生 在 俄 亥 俄 州 辛 辛 那 提 市 以 北 约 十 五 英 里 的 郊 区 布 鲁 艾 施 被 发 现 她 被 找 到 时 身 穿 t 恤 衫 和 内 裤 躺 在 路 边 的 地 上 看 上 去 服 用 了 大 量 药 物
- zipformer-int8 wrote: 二十九岁的妈啦巴拉十八 RAMILIAM医生在俄亥俄州辛辛那提示以北约十五公里的郊区布鲁艾市被发现他被找到时身穿剃须山和内裤躺在路边的地上看上去不用了大量的药物
  - as compared: 二 十 九 岁 的 妈 啦 巴 拉 十 八 ramiliam 医 生 在 俄 亥 俄 州 辛 辛 那 提 示 以 北 约 十 五 公 里 的 郊 区 布 鲁 艾 市 被 发 现 他 被 找 到 时 身 穿 剃 须 山 和 内 裤 躺 在 路 边 的 地 上 看 上 去 不 用 了 大 量 的 药 物
  - 16 errors in 66 units
- conformer-int8 wrote: 二十九岁的马拉尔巴拉斯巴拉米脸医生在俄亥俄州辛辛那提市以北约十五公里的郊区布鲁爱是被发现他被找到时身穿T恤衫和内裤躺在路边的地上看上去服用了大量的药物
  - as compared: 二 十 九 岁 的 马 拉 尔 巴 拉 斯 巴 拉 米 脸 医 生 在 俄 亥 俄 州 辛 辛 那 提 市 以 北 约 十 五 公 里 的 郊 区 布 鲁 爱 是 被 发 现 他 被 找 到 时 身 穿 t 恤 衫 和 内 裤 躺 在 路 边 的 地 上 看 上 去 服 用 了 大 量 的 药 物
  - 15 errors in 66 units
- whisper-small-int8 wrote: 29岁的妈兰巴拉斯巴伦米莲医生在俄亥俄州星星大提市以北约15公里的郊区布鲁埃斯被发现她被找到时身穿T恤衫和内裤躺在路边的地上看上去服用了大量的药物
  - as compared: 二 十 九 岁 的 妈 兰 巴 拉 斯 巴 伦 米 莲 医 生 在 俄 亥 俄 州 星 星 大 提 市 以 北 约 十 五 公 里 的 郊 区 布 鲁 埃 斯 被 发 现 她 被 找 到 时 身 穿 t 恤 衫 和 内 裤 躺 在 路 边 的 地 上 看 上 去 服 用 了 大 量 的 药 物
  - 16 errors in 66 units

## 4. test-042

- Reference as written: 802.11n 标准在 2.4Ghz 和 5.0Ghz 频率上都可运行。
- Reference as compared: 八 百 零 二 点 一 一 n 标 准 在 二 点 四 ghz 和 五 点 零 ghz 频 率 上 都 可 运 行
- zipformer-int8 wrote: 八零二点一 N标准在二点四级合符合五 G和子频率上都可以预先
  - as compared: 八 零 二 点 一 n 标 准 在 二 点 四 级 合 符 合 五 g 和 子 频 率 上 都 可 以 预 先
  - 12 errors in 27 units
- conformer-int8 wrote: 八百零二一恩标准在二十四级赫兹格五G赫子频率上都可以运行
  - as compared: 八 百 零 二 一 恩 标 准 在 二 十 四 级 赫 兹 格 五 g 赫 子 频 率 上 都 可 以 运 行
  - 12 errors in 27 units
- whisper-small-int8 wrote: 802.1N 标准在2.4GHz或5GHz频率上都可以预浅
  - as compared: 八 百 零 二 点 一 n 标 准 在 二 点 四 ghz 或 五 ghz 频 率 上 都 可 以 预 浅
  - 7 errors in 27 units

## 5. test-002

- Reference as written: 对于哪些加工物品是古董，没有统一的定义。一些税务机构将 100 年以上的物品定义为古董。
- Reference as compared: 对 于 哪 些 加 工 物 品 是 古 董 没 有 统 一 的 定 义 一 些 税 务 机 构 将 一 百 年 以 上 的 物 品 定 义 为 古 董
- zipformer-int8 wrote: 对于哪些加工物品是古董没有统一的定义一些税务机构将一百年以上的物品定义为古董
  - as compared: 对 于 哪 些 加 工 物 品 是 古 董 没 有 统 一 的 定 义 一 些 税 务 机 构 将 一 百 年 以 上 的 物 品 定 义 为 古 董
  - 0 errors in 38 units
- conformer-int8 wrote: 对于哪些加工物品是古董没有统一的定义一些税务机构将一百年以上的物品定义为古董
  - as compared: 对 于 哪 些 加 工 物 品 是 古 董 没 有 统 一 的 定 义 一 些 税 务 机 构 将 一 百 年 以 上 的 物 品 定 义 为 古 董
  - 0 errors in 38 units
- whisper-small-int8 wrote: 对于哪些加工物品是股东,没有统一的定义,一些税务机构将100年以上的物品定义为股东。
  - as compared: 对 于 哪 些 加 工 物 品 是 股 东 没 有 统 一 的 定 义 一 些 税 务 机 构 将 一 百 年 以 上 的 物 品 定 义 为 股 东
  - 4 errors in 38 units

## 6. test-013

- Reference as written: 20 世纪 60 年代，布热津斯基先是为约翰·福特·肯尼迪效力，担任他的顾问，后来又为林登·贝恩斯·约翰逊政府工作。
- Reference as compared: 二 十 世 纪 六 十 年 代 布 热 津 斯 基 先 是 为 约 翰 福 特 肯 尼 迪 效 力 担 任 他 的 顾 问 后 来 又 为 林 登 贝 恩 斯 约 翰 逊 政 府 工 作
- zipformer-int8 wrote: 二十世纪六十年代不热丁司机先是为约翰福特肯尼迪效力担任他的顾问后来又为林根贝恩斯约翰逊政府工作
  - as compared: 二 十 世 纪 六 十 年 代 不 热 丁 司 机 先 是 为 约 翰 福 特 肯 尼 迪 效 力 担 任 他 的 顾 问 后 来 又 为 林 根 贝 恩 斯 约 翰 逊 政 府 工 作
  - 5 errors in 47 units
- conformer-int8 wrote: 二十世纪六十年代福热丁斯基先是为约翰福特肯尼迪效力担任他的顾问后来又为零登贝恩斯约翰逊政府工作
  - as compared: 二 十 世 纪 六 十 年 代 福 热 丁 斯 基 先 是 为 约 翰 福 特 肯 尼 迪 效 力 担 任 他 的 顾 问 后 来 又 为 零 登 贝 恩 斯 约 翰 逊 政 府 工 作
  - 3 errors in 47 units
- whisper-small-int8 wrote: 20世纪六十年代,福热金斯基先是为约翰福特肯尼迪效力,担任他的顾问,后来又为林登贝恩斯约翰迅政府工作。
  - as compared: 二 十 世 纪 六 十 年 代 福 热 金 斯 基 先 是 为 约 翰 福 特 肯 尼 迪 效 力 担 任 他 的 顾 问 后 来 又 为 林 登 贝 恩 斯 约 翰 迅 政 府 工 作
  - 3 errors in 47 units

## 7. test-079

- Reference as written: 摩尔多瓦的首都是基希讷乌。当地语言是罗马尼亚语，但俄语也被广泛使用。
- Reference as compared: 摩 尔 多 瓦 的 首 都 是 基 希 讷 乌 当 地 语 言 是 罗 马 尼 亚 语 但 俄 语 也 被 广 泛 使 用
- zipformer-int8 wrote: 摩尔多瓦的首都是新基纳污当地的语言是罗马尼亚语但俄语也被广泛使用
  - as compared: 摩 尔 多 瓦 的 首 都 是 新 基 纳 污 当 地 的 语 言 是 罗 马 尼 亚 语 但 俄 语 也 被 广 泛 使 用
  - 5 errors in 31 units
- conformer-int8 wrote: 摩尔多尔多瓦的首都市辛基那乌当地的语言是罗马尼亚语但俄语也被广泛使用了
  - as compared: 摩 尔 多 尔 多 瓦 的 首 都 市 辛 基 那 乌 当 地 的 语 言 是 罗 马 尼 亚 语 但 俄 语 也 被 广 泛 使 用 了
  - 8 errors in 31 units
- whisper-small-int8 wrote: 萌尔多瓦的首都是新基纳屋当地的语言是罗马尼亚语但鹅鱼也被广泛使用
  - as compared: 萌 尔 多 瓦 的 首 都 是 新 基 纳 屋 当 地 的 语 言 是 罗 马 尼 亚 语 但 鹅 鱼 也 被 广 泛 使 用
  - 8 errors in 31 units

## 8. test-015

- Reference as written: 我们用植物做房子，用植物做衣服。我们吃的大部分食物都是植物。没有植物，动物就不能生存。
- Reference as compared: 我 们 用 植 物 做 房 子 用 植 物 做 衣 服 我 们 吃 的 大 部 分 食 物 都 是 植 物 没 有 植 物 动 物 就 不 能 生 存
- zipformer-int8 wrote: 我们用植物做房子用植物做衣服我们吃的大部分食物都是植物没有植物动物就不能生气
  - as compared: 我 们 用 植 物 做 房 子 用 植 物 做 衣 服 我 们 吃 的 大 部 分 食 物 都 是 植 物 没 有 植 物 动 物 就 不 能 生 气
  - 1 errors in 38 units
- conformer-int8 wrote: 我们用植物做房子用植物做衣服我们吃的大部分食物都是植物没有植物动物就不能生存
  - as compared: 我 们 用 植 物 做 房 子 用 植 物 做 衣 服 我 们 吃 的 大 部 分 食 物 都 是 植 物 没 有 植 物 动 物 就 不 能 生 存
  - 0 errors in 38 units
- whisper-small-int8 wrote: 我們用植物做房子用植物做衣服我們吃的大部分食物都是植物沒有植物動物就不能生存
  - as compared: 我 们 用 植 物 做 房 子 用 植 物 做 衣 服 我 们 吃 的 大 部 分 食 物 都 是 植 物 没 有 植 物 动 物 就 不 能 生 存
  - 0 errors in 38 units

## 9. test-056

- Reference as written: 它的舌头有可能是分叉的，对此我们尚不确定。它的食物包括海龟、大型鱼类、其他沧龙，甚至会吃人。
- Reference as compared: 它 的 舌 头 有 可 能 是 分 叉 的 对 此 我 们 尚 不 确 定 它 的 食 物 包 括 海 龟 大 型 鱼 类 其 他 沧 龙 甚 至 会 吃 人
- zipformer-int8 wrote: 开着舌头有可能是分叉的对此我们上不确定他的食物包括海龟大型鱼类其他苍龙会甚至会吃人
  - as compared: 开 着 舌 头 有 可 能 是 分 叉 的 对 此 我 们 上 不 确 定 他 的 食 物 包 括 海 龟 大 型 鱼 类 其 他 苍 龙 会 甚 至 会 吃 人
  - 6 errors in 40 units
- conformer-int8 wrote: 它的舌头有可能是分叉的对此我们尚不确定它的食物包括海龟大型鱼类其他苍龙会甚至会吃人
  - as compared: 它 的 舌 头 有 可 能 是 分 叉 的 对 此 我 们 尚 不 确 定 它 的 食 物 包 括 海 龟 大 型 鱼 类 其 他 苍 龙 会 甚 至 会 吃 人
  - 2 errors in 40 units
- whisper-small-int8 wrote: 它的舌頭有可能是分岔的對此我們善不確定它的食物包括海龜大型魚類其他蒼龍甚至會驅人
  - as compared: 它 的 舌 头 有 可 能 是 分 岔 的 对 此 我 们 善 不 确 定 它 的 食 物 包 括 海 龟 大 型 鱼 类 其 他 苍 龙 甚 至 会 驱 人
  - 4 errors in 40 units

## 10. test-065

- Reference as written: 我们同意美国奥委会的声明，与其吊销执照，不如在我们组织内部继续推进有意义的变革，可能更有利于维护运动员和俱乐部的利益及其运动。
- Reference as compared: 我 们 同 意 美 国 奥 委 会 的 声 明 与 其 吊 销 执 照 不 如 在 我 们 组 织 内 部 继 续 推 进 有 意 义 的 变 革 可 能 更 有 利 于 维 护 运 动 员 和 俱 乐 部 的 利 益 及 其 运 动
- zipformer-int8 wrote: 我们同意美国奥委会的声明与其吊销执照不如在我们组组织内部继续推进有意义的变革可能更有利于维护运动员和俱乐部的利益及其运动
  - as compared: 我 们 同 意 美 国 奥 委 会 的 声 明 与 其 吊 销 执 照 不 如 在 我 们 组 组 织 内 部 继 续 推 进 有 意 义 的 变 革 可 能 更 有 利 于 维 护 运 动 员 和 俱 乐 部 的 利 益 及 其 运 动
  - 1 errors in 59 units
- conformer-int8 wrote: 我们同意美国奥委会的声明与其吊销执照不如在我们组组织内部继续推进有意义的变革可能更有利于维护运动员和俱乐部的利益及其运动
  - as compared: 我 们 同 意 美 国 奥 委 会 的 声 明 与 其 吊 销 执 照 不 如 在 我 们 组 组 织 内 部 继 续 推 进 有 意 义 的 变 革 可 能 更 有 利 于 维 护 运 动 员 和 俱 乐 部 的 利 益 及 其 运 动
  - 1 errors in 59 units
- whisper-small-int8 wrote: 我们同意美国奥委会的声明,与其吊销执造,不如在我们组织内部继续推进有意义的变合,可能更有利于维护运动员和俱乐部的利益继续运动。
  - as compared: 我 们 同 意 美 国 奥 委 会 的 声 明 与 其 吊 销 执 造 不 如 在 我 们 组 织 内 部 继 续 推 进 有 意 义 的 变 合 可 能 更 有 利 于 维 护 运 动 员 和 俱 乐 部 的 利 益 继 续 运 动
  - 4 errors in 59 units
