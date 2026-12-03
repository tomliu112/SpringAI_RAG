package com.lqn.config;

import io.qdrant.client.QdrantClient;
import io.qdrant.client.grpc.Collections;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.Resource;
import java.util.Map;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.transformers.TransformersEmbeddingModel;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.io.DefaultResourceLoader;
import org.springframework.core.io.ResourceLoader;

@Configuration
public class LocalEmbeddingConfig {
    static {
        // 关键：强制 DJL 搜索纯 Java 实现，不加载 native 库
        System.setProperty("ai.djl.huggingface.tokenizers.native", "false");
    }

    private static final String COLLECTION_NAME = "contract_knowledge";

    private static final int DENSE_DIMENSIONS = 1024;
    @Resource
    private QdrantClient qdrantClient;

    @PostConstruct
    public void init() throws Exception {

        // 判断 Collection 是否存在
        boolean exists = qdrantClient
            .collectionExistsAsync(COLLECTION_NAME)
            .get();

        if (exists) {
            System.out.println("Collection 已存在，无需创建");
            return;
        }
        createCollection();
    }

    /**
     * 创建 Dense + Sparse 双向量 Collection
     */
    private void createCollection() throws Exception {

        // Dense Vector 配置
        Map<String, Collections.VectorParams> denseConfig = Map.of(
            "dense",
            Collections.VectorParams.newBuilder()
                .setSize(DENSE_DIMENSIONS)
                .setDistance(Collections.Distance.Cosine)
                .build()
        );

        // Sparse Vector 配置
        Map<String, Collections.SparseVectorParams> sparseConfig = Map.of(
            "sparse",
            Collections.SparseVectorParams.newBuilder()
                .setModifier(Collections.Modifier.Idf)
                .build());

        Collections.CreateCollection request = Collections.CreateCollection.newBuilder()
            .setCollectionName(COLLECTION_NAME)

            // Named Dense Vectors
            .setVectorsConfig(
                Collections.VectorsConfig.newBuilder()
                    .setParamsMap(
                        Collections.VectorParamsMap.newBuilder()
                            .putAllMap(denseConfig)
                            .build()
                    )
                    .build()
            )

            // Named Sparse Vectors
            .setSparseVectorsConfig(
                Collections.SparseVectorConfig.newBuilder()
                    .putAllMap(sparseConfig)
                    .build()
            )

            .build();

        qdrantClient.createCollectionAsync(request).get();

        System.out.println(
            "Qdrant Collection created: " + COLLECTION_NAME
        );
    }

    @Bean
    public EmbeddingModel embeddingModel() throws Exception {
        ResourceLoader resourceLoader = new DefaultResourceLoader();
        // 关键：强制指定引擎，避开 PyTorch 的坑
        System.setProperty("DJL_DEFAULT_ENGINE", "OnnxRuntime");
        // 1.0.6 版本手动配置
        TransformersEmbeddingModel model = new TransformersEmbeddingModel();

        // 设置模型文件路径
        model.setModelResource(resourceLoader.getResource("classpath:/model/model_quantized.onnx"));
        // 设置分词器路径
        model.setTokenizerResource(resourceLoader.getResource("classpath:/model/tokenizer.json"));

        // 关键：1.0.6 必须手动调用初始化
        model.afterPropertiesSet();

        return model;
    }
}