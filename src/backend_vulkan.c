/* backend_vulkan.c — backend Vulkan REAL para o GEMM.
 *
 * Expõe tn_vk_init()/tn_vk_gemm_bias() (ver backend_internal.h). NÃO aborta: em
 * qualquer erro retorna 0 e o dispatcher (backend.c) cai para a CPU. Compute
 * shader em src/shaders/gemm.comp -> SPIR-V embutido em gemm_spv.h pelo CMake.
 *
 * Buffers HOST_VISIBLE|HOST_COHERENT (sem staging) — simples e correto; para
 * máxima performance, migre para DEVICE_LOCAL + staging. Requer o Vulkan SDK no
 * build. Valide contra a CPU com tiner-train --gradcheck.
 */
#include "backend_internal.h"
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gemm_spv.h"   /* gerado: gemm_spv[], gemm_spv_len */

/* Em funções que retornam int, propaga falha sem abortar. */
#define VK_TRY(x) do { if ((x) != VK_SUCCESS) return 0; } while (0)

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *mapped; VkDeviceSize cap; } Buf;

static struct {
    int ready;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    uint32_t qfam;
    VkQueue queue;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
    VkShaderModule shader;
    Buf A, B, BI, C;
    uint32_t memHostIdx;
} g;

typedef struct { int M, N, K, transB, hasBias; } Push;

static int find_host_mem(uint32_t *out) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g.phys, &mp);
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mp.memoryTypes[i].propertyFlags & want) == want) { *out = i; return 1; }
    return 0;
}

static int buf_ensure(Buf *b, VkDeviceSize bytes) {
    if (b->cap >= bytes && b->buf) return 1;
    if (b->mapped) { vkUnmapMemory(g.dev, b->mem); b->mapped = NULL; }
    if (b->buf) vkDestroyBuffer(g.dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(g.dev, b->mem, NULL);
    b->buf = VK_NULL_HANDLE; b->mem = VK_NULL_HANDLE; b->cap = 0;
    if (bytes < 256) bytes = 256;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_TRY(vkCreateBuffer(g.dev, &bi, NULL, &b->buf));
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(g.dev, b->buf, &req);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size; ai.memoryTypeIndex = g.memHostIdx;
    VK_TRY(vkAllocateMemory(g.dev, &ai, NULL, &b->mem));
    VK_TRY(vkBindBufferMemory(g.dev, b->buf, b->mem, 0));
    VK_TRY(vkMapMemory(g.dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->mapped));
    b->cap = bytes;
    return 1;
}

int tn_vk_init(void) {
    if (g.ready) return 1;

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "tiner"; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VK_TRY(vkCreateInstance(&ici, NULL, &g.inst));

    uint32_t nd = 0;
    if (vkEnumeratePhysicalDevices(g.inst, &nd, NULL) != VK_SUCCESS || nd == 0) return 0;
    VkPhysicalDevice *devs = (VkPhysicalDevice *)malloc(sizeof(VkPhysicalDevice) * nd);
    if (!devs) return 0;
    vkEnumeratePhysicalDevices(g.inst, &nd, devs);
    g.phys = devs[0]; free(devs);

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &nq, NULL);
    VkQueueFamilyProperties *qs = (VkQueueFamilyProperties *)malloc(sizeof(VkQueueFamilyProperties) * nq);
    if (!qs) return 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &nq, qs);
    g.qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i)
        if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g.qfam = i; break; }
    free(qs);
    if (g.qfam == UINT32_MAX) return 0;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = g.qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VK_TRY(vkCreateDevice(g.phys, &dci, NULL, &g.dev));
    vkGetDeviceQueue(g.dev, g.qfam, 0, &g.queue);
    if (!find_host_mem(&g.memHostIdx)) return 0;

    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = g.qfam;
    VK_TRY(vkCreateCommandPool(g.dev, &pci, NULL, &g.pool));
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = g.pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    VK_TRY(vkAllocateCommandBuffers(g.dev, &cbi, &g.cmd));

    VkDescriptorSetLayoutBinding b[4];
    for (int i = 0; i < 4; ++i) {
        b[i] = (VkDescriptorSetLayoutBinding){0};
        b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dlci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dlci.bindingCount = 4; dlci.pBindings = b;
    VK_TRY(vkCreateDescriptorSetLayout(g.dev, &dlci, NULL, &g.dsl));

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push) };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &g.dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VK_TRY(vkCreatePipelineLayout(g.dev, &plci, NULL, &g.pl));

    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = gemm_spv_len;
    uint32_t *code = (uint32_t *)malloc(gemm_spv_len);   /* cópia alinhada a 4 bytes */
    if (!code) return 0;
    memcpy(code, gemm_spv, gemm_spv_len);
    smci.pCode = code;
    VkResult sm = vkCreateShaderModule(g.dev, &smci, NULL, &g.shader);
    free(code);
    if (sm != VK_SUCCESS) return 0;

    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = g.shader; cpci.stage.pName = "main";
    cpci.layout = g.pl;
    VK_TRY(vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpci, NULL, &g.pipe));

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    VK_TRY(vkCreateDescriptorPool(g.dev, &dpci, NULL, &g.dpool));
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsai.descriptorPool = g.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &g.dsl;
    VK_TRY(vkAllocateDescriptorSets(g.dev, &dsai, &g.dset));

    g.ready = 1;
    return 1;
}

static void update_descriptors(void) {
    VkBuffer bufs[4] = { g.A.buf, g.B.buf, g.BI.buf, g.C.buf };
    VkDescriptorBufferInfo dbi[4]; VkWriteDescriptorSet w[4];
    for (int i = 0; i < 4; ++i) {
        dbi[i] = (VkDescriptorBufferInfo){ bufs[i], 0, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w[i].dstSet = g.dset; w[i].dstBinding = i; w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(g.dev, 4, w, 0, NULL);
}

int tn_vk_gemm_bias(int M, int N, int K, const float *A, const float *B,
                    const float *bias, float *C, int transB) {
    if (!g.ready) return 0;

    if (!buf_ensure(&g.A,  (VkDeviceSize)M * K * sizeof(float))) return 0;
    if (!buf_ensure(&g.B,  (VkDeviceSize)K * N * sizeof(float))) return 0;
    if (!buf_ensure(&g.BI, (VkDeviceSize)N * sizeof(float)))     return 0;
    if (!buf_ensure(&g.C,  (VkDeviceSize)M * N * sizeof(float))) return 0;

    memcpy(g.A.mapped, A, (size_t)M * K * sizeof(float));
    memcpy(g.B.mapped, B, (size_t)K * N * sizeof(float));
    if (bias) memcpy(g.BI.mapped, bias, (size_t)N * sizeof(float));

    update_descriptors();

    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_TRY(vkBeginCommandBuffer(g.cmd, &bi));
    vkCmdBindPipeline(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipe);
    vkCmdBindDescriptorSets(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pl, 0, 1, &g.dset, 0, NULL);
    Push pc = { M, N, K, transB, bias ? 1 : 0 };
    vkCmdPushConstants(g.cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(g.cmd, (N + 15) / 16, (M + 15) / 16, 1);
    VK_TRY(vkEndCommandBuffer(g.cmd));

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &g.cmd;
    VK_TRY(vkQueueSubmit(g.queue, 1, &si, VK_NULL_HANDLE));
    VK_TRY(vkQueueWaitIdle(g.queue));

    memcpy(C, g.C.mapped, (size_t)M * N * sizeof(float));
    return 1;
}
