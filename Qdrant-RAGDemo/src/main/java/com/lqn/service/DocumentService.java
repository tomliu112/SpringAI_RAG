package com.lqn.service;

import com.lqn.qdrant.QdrantVectorStore;
import com.lqn.util.SentenceSplitter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import lombok.extern.slf4j.Slf4j;
import org.apache.tika.Tika;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

@Service
@Slf4j
public class DocumentService {

    @Autowired
    private QdrantVectorStore vectorStore;

    private final Tika tika = new Tika();

    /**
     * 处理文档并存储到向量数据库
     */
    public String processDocument(String file) throws IOException {
        try {
            String userDir = System.getProperty("user.dir");
            System.out.println(userDir);
            Path filePath = Paths.get(userDir + "" + file);
            // 提取文本内容
            String content = tika.parseToString(filePath.toFile());

            // 创建文档对象
            Document document = new Document(content);

            // 添加元数据
            Map<String, Object> metadata = new HashMap<>();
            String documentId = UUID.randomUUID().toString();

            metadata.put("documentId", documentId);
            metadata.put("filepath", filePath.toString());
            metadata.put("filesize", (double) Files.size(filePath));
            metadata.put("uploadTime", new Date().toString());
            metadata.put("contentType", Files.probeContentType(filePath));

            document.getMetadata().putAll(metadata);

            // 2. 按句子切分
            List<String> sentences =
                SentenceSplitter.split(content);

            // 保存到向量数据库
            vectorStore.importToQdrant(sentences);
            return documentId;
        } catch (Exception e) {
            log.error("处理文档失败: ", e);

            throw new IOException("处理文档失败: " + e.getMessage(), e);
        }
    }

    public List<Document> denseSearch(String query) {
        return vectorStore.doDenseSearch(
            SearchRequest.builder()
                .query(query)
                .topK(5)
                //相似度阈值，评分小于阈值的会被过滤
                .similarityThreshold(0.2)
                .build()
        );
    }

    public List<Document> hybridSearch(String query) {
        return vectorStore.doHybridSearch(
            SearchRequest.builder()
                .query(query)
                .topK(5)
                .similarityThreshold(0.2)
                .build()
        );
    }
}