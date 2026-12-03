package com.lqn.controller;

import com.lqn.service.DocumentService;
import io.qdrant.client.QdrantClient;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.springframework.ai.document.Document;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.core.io.support.ResourcePatternResolver;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api")
public class RAGController {

    @Autowired
    private QdrantClient client;

    @Autowired
    private DocumentService documentService;

    @Autowired
    private ResourcePatternResolver resourcePatternResolver;

    @GetMapping("/import_data")
    public ResponseEntity<Map<String, Object>> importData() {
        Map<String, Object> response = new HashMap<>();

        try {
            documentService.processDocument("/Qdrant-RAGDemo/src/main/resources/合同.txt");
            response.put("success", true);
            response.put("message", "导入数据成功");
        } catch (Exception e) {
            response.put("success", false);
            response.put("message", "导入数据失败: " + e.getMessage());
        }

        return ResponseEntity.ok(response);
    }

    @PostMapping("/dense_search")
    public ResponseEntity<Map<String, Object>> search(@RequestBody List<String> query
    ) {
        Map<String, Object> response = new HashMap<>();

        try {
            List<Document> re = documentService.denseSearch(query.get(0));
            response.put("match", re);
        } catch (Exception e) {
            response.put("success", false);
            response.put("message", "稠密检索失败: " + e.getMessage());
        }

        return ResponseEntity.ok(response);
    }

    @PostMapping("/hybrid_search")
    public ResponseEntity<Map<String, Object>> hybridSearch(@RequestBody List<String> query
    ) {
        Map<String, Object> response = new HashMap<>();

        try {
            List<Document> re = documentService.hybridSearch(query.get(0));
            response.put("match", re);
        } catch (Exception e) {
            response.put("success", false);
            response.put("message", "混合搜索失败: " + e.getMessage());
        }

        return ResponseEntity.ok(response);
    }
}